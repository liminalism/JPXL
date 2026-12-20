//! Diagnostic for one CLI encode per process. Only the initial anchor is observed.
use std::sync::{Mutex, atomic::{AtomicBool, Ordering}};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static BLOCKS: Mutex<Vec<Block>> = Mutex::new(Vec::new());

#[derive(Default)]
pub(super) struct Block {
    pub(super) area: usize,
    pub(super) error: [f64; 12],
    pub(super) ac: [f64; 3],
    pub(super) zeros: [f64; 3],
    pub(super) factors: [f64; 2],
}

pub(super) fn start() {
    assert!(!ACTIVE.swap(true, Ordering::Relaxed));
}

pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

impl Block {
    pub(super) fn add(&mut self, c: usize, band: usize, residual: f32) {
        self.error[c * 4 + band] += f64::from(residual).powi(2);
    }

    pub(super) fn save(self) {
        BLOCKS.lock().unwrap().push(self);
    }
}

pub(super) fn finish() -> Vec<f64> {
    ACTIVE.store(false, Ordering::Relaxed);
    let mut blocks = std::mem::take(&mut *BLOCKS.lock().unwrap());
    // Workers finish out of order. Sort by all inputs to the reduction.
    blocks.sort_unstable_by(|a,b| a.area.cmp(&b.area)
        .then_with(|| a.error.partial_cmp(&b.error).unwrap())
        .then_with(|| a.ac.partial_cmp(&b.ac).unwrap())
        .then_with(|| a.zeros.partial_cmp(&b.zeros).unwrap())
        .then_with(|| a.factors.partial_cmp(&b.factors).unwrap()));
    let n = blocks.iter().map(|b| b.area).sum::<usize>() as f64;
    assert!(n > 0.0);
    let mut v = [0.0; 30];
    for b in blocks {
        let a = b.area as f64;
        // VarDCT forward coefficients are averages. LF samples are per 8x8.
        for c in 0..3 {
            let mut energy = 0.0;
            for k in 0..4 {
                let i = 4*c+k;
                let e = b.error[i] / if k == 0 {a} else {1.0};
                v[i] += a * e;
                energy += e;
            }
            v[12+c] += a * energy.powi(2);
            v[15+c] += a * b.ac[c];
            v[18+c] += a * energy / (b.ac[c]+1e-6);
            v[21+c] += b.zeros[c] / 63.0;
            v[24+c] += a * (energy/(b.ac[c]+1e-6)).powi(2);
        }
        v[27] += a * a.ln();
        v[28] += a * b.factors[0];
        v[29] += a * b.factors[1];
    }
    v.iter().enumerate().map(|(i,x)| match i {
        21..=23 | 27.. => x/n,
        _ => (x/n+1e-20).ln(),
    }).collect()
}
