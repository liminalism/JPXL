use crate::pool::{MapSums, ChannelTerms, MomentBands, accumulate_band};
use crate::ssimulacra2::{ScaleTerms, weighted_error, remap};
use crate::reference::{ReferenceScale, convert_planes, downscale_planes};
use crate::executor::SerialExecutor;
use jpxl_encode::vardct::Tile13;

#[derive(Default)]
struct Buffers13 {
    src: Vec<f32>, cand: Vec<f32>, mu: Vec<f32>, sq: Vec<f32>, cross: Vec<f32>,
    delta: Vec<f32>, sum: Vec<f32>,
}

fn local_maps(rs: &ReferenceScale, c: usize, x: usize, y: usize, n: usize, xy: &[f32],
              blur: &mut crate::blur::Blur, b: &mut Buffers13) -> MapSums {
    let stride = n+10;
    let w = rs.width;
    let source = &rs.xyb[c];
    let mu = &rs.mu.as_ref().expect("retained moments")[c];
    let sq = &rs.s11.as_ref().expect("retained moments")[c];
    for plane in [&mut b.src,&mut b.cand,&mut b.mu,&mut b.sq,&mut b.cross] {
        plane.resize(stride*stride,0.);
    }
    b.src.fill(0.);
    let l = x.saturating_sub(5);
    let r = (x+n+5).min(w);
    for fy in y.saturating_sub(5)..(y+n+5).min(rs.height) {
        let j = (fy+5-y)*stride+l+5-x;
        b.src[j..j+r-l].copy_from_slice(&source[fy*w+l..fy*w+r]);
    }
    b.cand.copy_from_slice(&b.src);
    for row in 0..n {
        let at = (row+5)*stride+5;
        b.cand[at..at+n].copy_from_slice(&xy[row*n..row*n+n]);
    }
    // Reuse full-frame moments as the exact baseline of all three filters.
    // For B = A + d, the covariance input changes by A*d, the square by (A+B)*d.
    b.delta.resize(stride*stride,0.);
    b.sum.resize(stride*stride,0.);
    for i in 0..stride*stride {
        b.delta[i]=b.cand[i]-b.src[i];
        b.sum[i]=b.cand[i]+b.src[i];
    }
    blur.blur_plane(&b.delta,&mut b.mu,stride,stride,&SerialExecutor);
    blur.blur_product_plane(&b.delta,&b.sum,&mut b.sq,stride,stride,&SerialExecutor);
    blur.blur_product_plane(&b.src,&b.delta,&mut b.cross,stride,stride,&SerialExecutor);
    let mut sums = MapSums::default();
    for row in 0..n {
        let i = (y+row)*w+x;
        let j = (row+5)*stride+5;
        for col in 0..n {
            b.mu[j+col]+=mu[i+col];
            b.sq[j+col]+=sq[i+col];
            b.cross[j+col]+=sq[i+col];
        }
        accumulate_band(&MomentBands {
            img1:&source[i..i+n], mu1:&mu[i..i+n], s11:&sq[i..i+n],
            img2:&b.cand[j..j+n], mu2:&b.mu[j..j+n], s22:&b.sq[j..j+n],
            s12:&b.cross[j..j+n],
        },&mut sums);
    }
    sums
}

fn pool13(reference: &PrecomputedReference, tiles: &[Tile13], cores: Vec<[Vec<f32>;3]>) -> f64 {
    assert_eq!(cores.len(),tiles.len());
    let count = reference.scale_count().min(5);
    let mut sums = vec![[MapSums::default();3];count];
    let mut blur = crate::blur::Blur::new();
    let mut buffers = Buffers13::default();
    let mut xy: [Vec<f32>;3]=Default::default();
    for (tile,mut rgb) in tiles.iter().zip(cores) {
        let mut half: [Vec<f32>;3]=Default::default();
        for (s,rs) in reference.scales().iter().take(count).enumerate() {
            let n = 64>>s;
            for p in &mut xy { p.resize(n*n,0.); }
            convert_planes(rgb.each_ref().map(Vec::as_slice),&mut xy,n,&SerialExecutor);
            for c in 0..3 {
                let mut m = local_maps(rs,c,tile.x as usize>>s,tile.y as usize>>s,n,
                                       &xy[c],&mut blur,&mut buffers);
                for a in [&mut m.ssim,&mut m.artifact,&mut m.detail_lost] {
                    for v in a { *v *= tile.weight; }
                }
                sums[s][c].add(&m);
            }
            if s+1<count {
                downscale_planes(rgb.each_ref().map(Vec::as_slice),n,n,&mut half,&SerialExecutor);
                std::mem::swap(&mut rgb,&mut half);
            }
        }
    }
    let terms: Vec<_> = sums.into_iter().enumerate().map(|(s,channels)| {
        let n = 64usize>>s;
        ScaleTerms {width:n as u32,height:n as u32,
            channels:channels.map(|m|ChannelTerms::from_sums(&m,n*n))}
    }).collect();
    remap(weighted_error(&terms))
}

#[test]
fn tile13_identity_with_true_edges_and_interior() {
    use jpxl_encode::vardct::Box13;
    let rgb: [Vec<f32>;3]=std::array::from_fn(|c| (0..160*128)
        .map(|i|((i*31+c*137+i/160)%257) as f32/256.).collect());
    let reference = PrecomputedReference::new_owned(160,128,rgb.clone(),
        ReferenceRetention::Moments,&SerialExecutor).unwrap();
    for (x,y) in [(0,0),(48,32),(96,64)] {
        let tile=Tile13{x,y,weight:1.,halo:Box13(0,0,0,0),lf:Box13(0,0,0,0)};
        let mut patch:[Vec<f32>;3]=Default::default();
        for c in 0..3 {
            for row in y..y+64 {
                let j=(row*160+x) as usize;
                patch[c].extend_from_slice(&rgb[c][j..j+64]);
            }
        }
        assert_eq!(pool13(&reference,&[tile],vec![patch.clone()]),100.);
        patch[1][2076] += 0.16;
        assert!(pool13(&reference,&[tile],vec![patch])<100.);
    }
}
