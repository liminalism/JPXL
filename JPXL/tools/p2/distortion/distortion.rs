//! Disposable quality pilot. The fixed DCT8 cover and default CfL are
//! pre-planning estimates, never a substitute for scoring the final plan.
use super::CandidateSearchContext;
use crate::*;
use crate::quantizer_ladder::{QuantizerChoice, Rung};

#[derive(Default)]
struct CandidateDistortionSummary {
    mean: [f64;12],
    fourth: [f64;12],
    lost: [f64;3],
    mass: [f64;3],
    dc_step: [f64;3],
    previous: [f64;3],
    count: u64,
}

impl CandidateDistortionSummary {
    fn block(&mut self, coeffs: [&[f32];3], lf:&LfQuantizer, hf:&HfQuantizer,
             gain:&[f32;64], adjacent:bool) -> Result<()> {
        let mut y=[0.0f32;64];
        for c in [1,0,2] {
            let src=coeffs[c];
            let mut residual=[0.0f32;64];
            let mut recon=[0.0f32;64];
            let mut q=[0i32;64];
            residual.copy_from_slice(src);
            if c==2 {
                for (x,v) in residual.iter_mut().zip(y) { *x-=v; }
            }
            hf.quantize_rect_lane_with_recon(c,&residual,&mut q,Some(&mut recon),8,8,1,1,true)?;
            // The HF lane clears its skipped LLF rectangle, including DC.
            q[0]=lf.quantize(residual[0],c)?;
            recon[0]=lf.reconstruct(q[0],c);
            if c==1 { y=recon; }
            let dc=f64::from(residual[0]-recon[0]);
            if adjacent { self.dc_step[c]+=(dc-self.previous[c]).powi(2); }
            self.previous[c]=dc;
            let mut energy=[0.0f32;4];
            let mut err=[0.0f32;4];
            let mut zero=0.0f32;
            for i in 0..64 {
                let band=match (i/8).max(i%8) {0=>0,1=>1,2|3=>2,_=>3};
                let power=src[i]*src[i];
                energy[band]+=power;
                err[band]+=gain[i]*(residual[i]-recon[i]).powi(2);
                if band>=2 && q[i]==0 { zero+=power; }
            }
            self.lost[c]+=f64::from(zero);
            self.mass[c]+=f64::from(energy[2]+energy[3]);
            for b in 0..4 {
                let j=4*c+b;
                let d=f64::from(err[b])/(f64::from(energy[b])+2.0e-5);
                self.mean[j]+=d;
                self.fourth[j]+=d.powi(4);
            }
        }
        self.count+=1;
        Ok(())
    }

    fn features(self)->Vec<f64>{
        let n=self.count.max(1) as f64;
        let mut v=Vec::new();
        for x in self.mean { v.push((1e-12+x/n).ln()); }
        for x in self.fourth { v.push((1e-12+(x/n).sqrt().sqrt()).ln()); }
        for c in 0..3 { v.push(self.lost[c]/(1e-15+self.mass[c])); }
        for d in self.dc_step { v.push((1e-15+d/n).ln()); }
        v
    }
}

#[test]
fn dc_survives_the_skipped_hf_slot() {
    let lf=LfQuantizer::new(45_000,16,0);
    let hf=HfQuantizer::new(TransformType::Dct8x8,45_000,1,2,2).unwrap();
    let mut y=[0.0f32;64];
    let zeros=[0.0f32;64];
    y[0]=0.56;
    let dc=lf.quantize(y[0],1).unwrap();
    assert_ne!(dc,0);
    let mut d=CandidateDistortionSummary::default();
    d.block([&zeros,&y,&zeros],&lf,&hf,&[1.0;64],false).unwrap();
    assert_eq!(d.previous[1], f64::from(y[0]-lf.reconstruct(dc,1)));
}

impl CandidateSearchContext<'_> {
    pub(crate) fn distortion_pair(&mut self, rungs:[Rung;2])->Result<[Vec<f64>;2]> {
        let mut req=*self.request;
        if req.rate_preset==RateSearchPreset::Fast { req.budget.aq_mode=AqMode::Off; }
        let make=|r| -> Result<_> {
            let choice=QuantizerChoice::at(r,req.quant_lf)?;
            let aq=AqSetup::build(self.atlas,&req,choice);
            let lf=LfQuantizer::new(aq.global_scale.get(),aq.quant_lf.get(),choice.extra_precision);
            let mut bank=Vec::new();
            for m in aq.muls() {
                let hf=HfQuantizer::new(TransformType::Dct8x8,aq.global_scale.get(),m.get(),
                    req.effective_x_qm_scale().get(),req.effective_b_qm_scale().get())?;
                bank.push((m.get(),hf));
            }
            Ok((aq,lf,bank,CandidateDistortionSummary::default()))
        };
        let mut arms=[make(rungs[0])?,make(rungs[1])?];
        let frame=self.transform_frame;
        let thin=u64::from(frame.width())*u64::from(frame.height())>500_000;
        // Smooth low-pass approximation for the optional restoration pass.
        let gain=std::array::from_fn(|i| if req.restoration.gaborish {
            (1.0+0.006*((i/8)*(i/8)+(i%8)*(i%8)) as f32).recip().powi(2)
        } else {1.0});
        let mut scratch=ForwardScratch::new();
        let geometry=FrameDecision{width:frame.width(),height:frame.height(),
            group_size_shift:VARDCT_GROUP_SIZE_SHIFT,num_passes:1,bits_per_sample:req.bits_per_sample}.geometry()?;
        for g in 0..geometry.num_lf_groups() {
            let mut bank=self.fwd_cache.group(g as usize)?.write().map_err(|_|PolicyError::Unsupported{what:"pilot cache"})?;
            let (rect,grid)=(bank.rect,bank.blocks);
            for by in 0..grid.height {
                let mut adjacent=false;
                for bx in 0..grid.width {
                    let (x,y)=(rect.x0+bx*8,rect.y0+by*8);
                    if thin && (x/8+3*(y/8))%4!=0 { continue; }
                    let fwd=bank.get_or_insert(frame,TransformType::Dct8x8,x,y,&mut scratch)?;
                    for (aq,lf,quants,out) in &mut arms {
                        let mul=aq.mul_for_footprint(x/8,y/8,1,1);
                        let (_,hf)=quants.iter().find(|(m,_)| *m==mul.get())
                            .ok_or(PolicyError::Unsupported{what:"pilot AQ multiplier"})?;
                        out.block(fwd.coeffs,lf,hf,&gain,adjacent)?;
                    }
                    adjacent=true;
                }
            }
        }
        Ok(arms.map(|a| a.3.features()))
    }
}
