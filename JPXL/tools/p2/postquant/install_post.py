"""Patch a disposable P1 plus cursor source tree, before its first render."""
import run
from pathlib import Path

run.check()
train = Path("train.py")
collector = train.read_text()
assert "len(a)==len(b)==35" in collector
# One observed plan, no finite-difference partner.
train.write_text(collector.replace("len(a)==len(b)==35", "len(a)==35 and b==[]"))
src = Path("JPXL/crates/jpxl-encode-policy/src")
lib = src / "lib.rs"
q = src / "quality.rs"
assert not (src / "postquant.rs").exists()
(src / "postquant.rs").write_bytes(Path("postquant.rs").read_bytes())
s = lib.read_text()
i = s.index("fn quantize_varblock(")
j = s.index("\n    Ok(())", i)
body = s[i:j]
body = body.replace("    qscratch.resize(lf_cells, cells);", """
    qscratch.resize(lf_cells, cells);
    let mut observed = postquant::active().then(||postquant::Block {
        area: lf_cells,
        factors: [f64::from(cfl.k_x_hf).abs(),f64::from(cfl.k_b_hf-1.0).abs()],
        ..Default::default()
    });""").replace("        write_lf(1, idx, q);", """
        write_lf(1, idx, q);
        if let Some(ref mut b)=observed {
            b.add(1,0,qscratch.lf_scratch[idx]-lf_quant.reconstruct(q,1));
        }""").replace("            write_lf(channel, idx, q);", """
            write_lf(channel, idx, q);
            if let Some(ref mut b)=observed {
                b.add(channel,0,target-lf_quant.reconstruct(q,channel));
            }""")
body += """
    if let Some(mut b)=observed {
        for row in 0..c_rows {
            let first=if row<llf_rows {llf_cols} else {0};
            for col in first..c_cols {
                let i=row*c_cols+col;
                let band=match (8*row/c_rows)+(8*col/c_cols) {
                    0..=2=>1, 3..=6=>2, _=>3,
                };
                let y=qscratch.d_y_hf[i];
                for (c,code,k) in [(0,qx[i],cfl.k_x_hf),(1,qy[i],0.0),(2,qb[i],cfl.k_b_hf)] {
                    let decoded=if c==1 {y} else {hf_quant.reconstruct(code,c,i)+k*y};
                    b.add(c,band,coeffs[c][i]-decoded);
                    b.ac[c]+=f64::from(coeffs[c][i]).powi(2);
                    b.zeros[c]+=f64::from(code==0);
                }
            }
        }
        b.save();
    }
"""
assert body.count("b.add(")==3
lib.write_text(s[:i]+body+s[j:]+"\nmod postquant;\n")
s=q.read_text()
mark="        let (pixels, geometry, structure) = if fresh || self.anchor.is_none() {"
assert s.count(mark)==1
s=s.replace(mark,"""
        let observe=self.policy_id==0 && self.anchor.is_none() && self.probes.is_empty()
            && std::env::var_os("P2_DIST").is_some();
        if observe {crate::postquant::start();}
"""+mark)
mark="        let score_start = Instant::now();"
assert s.count(mark)==3
s=s.replace(mark,"""
        if observe {
            let mut x=crate::postquant::finish();
            let beta=self.prior_beta.unwrap_or(PRIOR_LOSS_EXPONENT).clamp(0.4,1.6);
            let l=loss(self.threshold()).ln();
            x.extend([ln_scale(rung),l,beta,l*l,ln_scale(rung)*l]);
            let dt=plan_start.elapsed().as_micros();
            if std::env::var_os("P2_COLLECT").is_some() {
                println!("pilot [{dt}, {},{x:?},[]]",rung.get());
                std::process::exit(0);
            }
            let w:Vec<f64>=std::fs::read_to_string("weights").unwrap()
                .split_whitespace().map(|s|s.parse().unwrap()).collect();
            assert_eq!(w.len(),x.len()+1);
            let estimate=w[0]+x.iter().zip(&w[1..]).map(|(a,b)|a*b).sum::<f64>();
            let desired=loss(self.threshold()+0.5*self.one_shot_band()).ln();
            let step=((estimate-desired)/beta).clamp(-0.35,0.45);
            let next=rung_for_scale((ln_scale(rung)+step).exp());
            let change=next!=rung && !(desired*2.0-l..=l).contains(&estimate);
            eprintln!("retarget {dt} {beta} {} {} 0",100.0-estimate.exp(),if change {step} else {0.0});
            if change {
                assert!(self.anchor.is_some());
                drop(pixels);
                return self.probe(next,false);
            }
        }
"""+mark,1)
q.write_text(s)
