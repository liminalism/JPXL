//! Standalone Colab experiment compiled as a jpxl-perceptual example.
//! Input files are packed RGB8 with no header. Production code is untouched.
use jpxl_perceptual::{LinearRgbView, score_pair};

fn linear(bytes: &[u8], operation: &str) -> [Vec<f32>; 3] {
    std::array::from_fn(|c| {
        bytes.iter().skip(c).step_by(3).map(|&b| {
            let x = f32::from(b) / 255.0;
            let v = jpxl_core::color::srgb_to_linear(x);
            match operation {
                "conversion" if x <= 0.04045 => (f64::from(b) / 255.0 / 12.92) as f32,
                "conversion" => ((f64::from(b) / 255.0 + 0.055) / 1.055).powf(2.4) as f32,
                "round" => (v * 65535.0).round() / 65535.0,
                _ => v,
            }
        }).collect()
    })
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let w = args[1].parse().unwrap();
    let h = args[2].parse().unwrap();
    let a = std::fs::read(&args[3]).unwrap();
    let b = std::fs::read(&args[4]).unwrap();
    for op in ["direct", "conversion", "round"] {
        let [ar, ag, ab] = linear(&a, op);
        let [br, bg, bb] = linear(&b, op);
        let source = LinearRgbView::new(w,h,&ar,&ag,&ab).unwrap();
        let candidate = LinearRgbView::new(w,h,&br,&bg,&bb).unwrap();
        println!("{op} {}",score_pair(source,candidate).unwrap().score);
    }
}
