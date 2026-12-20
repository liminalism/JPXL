if fresh && self.policy_id==0 && self.probes.is_empty()
            && let Ok(mode)=std::env::var("P2_TILE")
        {
            assert!(self.anchor_reuse_cfl && matches!(mode.as_str(),"tile_1pt"|"tile_2pt"));
            let check=std::env::var_os("P2_CHECK").is_some();
            let clock=Instant::now();
            let (m,tiles)=self.ctx.tiles13(pixels.plan(),&geometry);
            let select_us=clock.elapsed().as_micros();
            let mut first=rung;
            let mut s0=0.;
            let mut s1=0.;
            let mut step=rung;
            let mut beta=PRIOR_LOSS_EXPONENT;
            let mut safe=false;
            let mut limited=false;
            let (mut selected,mut total,mut q_us,mut step_us)=(0,0,0,0);
            let mut level_us=0;
            if !tiles.is_empty() {
                let level=Instant::now();
                s0=self.evaluator.tile_score13(pixels.plan(),&tiles,check.then_some(&pixels));
                level_us=level.elapsed().as_micros();
                assert!(s0.is_finite());
                let q=self.threshold();
                safe=(q+0.20..=q+self.one_shot_band()-0.20).contains(&s0);
                if !safe {
                    let aim=aim_score_for(q,self.budget.reserve);
                    let diff=neg_ln_loss(aim)-neg_ln_loss(s0);
                    if mode=="tile_2pt" {
                        let unit=std::f64::consts::LN_2;
                        let d=(diff.abs()/beta/unit).clamp(0.25,1.25)*diff.signum();
                        let start=ln_scale(rung);
                        step=rung_for_scale((start+d*unit).exp());
                        let span=(ln_scale(step)-start).abs()/unit;
                        if !(0.25..=1.25).contains(&span) {
                            let up=(d>0.)==(span<0.25);
                            step=Rung::new(if up { step.get().saturating_add(1).min(Rung::TOP.get()) }
                                           else { step.get().saturating_sub(1) });
                        }
                        let dx=ln_scale(step)-start;
                        limited=!(0.25..=1.25).contains(&(dx.abs()/unit));
                        if !limited {
                            let begin=Instant::now();
                            let quant=QuantizerChoice::at(step,self.request.quant_lf)?;
                            let anchor=self.anchor.as_ref().expect("initial anchor");
                            let (partial,used,all)=self.ctx.sparse13(self.request,quant,
                                self.enable_cfl,self.structure_tier,anchor,&tiles)?;
                            selected=used;
                            total=all;
                            q_us=begin.elapsed().as_micros();
                            let oracle=if check {
                                Some(self.ctx.pixel_plan_for(self.request,quant,self.enable_cfl,
                                    self.structure_tier,AnchorReuse::CoverAndCfl(anchor),None)?.0)
                            } else { None };
                            let score=Instant::now();
                            s1=self.evaluator.tile_score13(&partial,&tiles,oracle.as_ref());
                            step_us=score.elapsed().as_micros();
                            assert!(s1.is_finite());
                            let slope=(neg_ln_loss(s1)-neg_ln_loss(s0))/dx;
                            if slope.is_finite() && slope>0. { beta=slope; }
                        }
                    }
                    let ratio=(diff/beta).exp().clamp(1./MAX_EXPANSION_JUMP,MAX_EXPANSION_JUMP);
                    let seed=rung_for_scale(ln_scale(rung).exp()*ratio);
                    first=force_progress(seed,rung,s0<aim,Progress::NudgeWhenStuck);
                }
            }
            let collection=clock.elapsed().as_micros();
            if std::env::var_os("JPXL_QUALITY_TRACE").is_some() {
                eprintln!("tile13 {m} {} {s0} {s1} {} {} {beta} {} {} {selected} {total} {select_us} {level_us} {q_us} {step_us} {collection}",
                    tiles.len(),effective_scale(step),effective_scale(first),u8::from(safe),u8::from(limited));
            }
            if first!=rung {
                drop(pixels);
                return self.probe(first,false);
            }
        }
