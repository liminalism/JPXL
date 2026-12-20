// Only traced diagnostics, after pricing. No search can use these scores.
    if std::env::var_os("JPXL_QUALITY_TRACE").is_some() {
        let winner = chosen.quantizer.rung;
        eprintln!("winner12 {} {} {} {}", winner.get(), effective_scale(winner),
                  nav.one_shot_band(), nav.band());
        if std::env::var("P2_OFFSET").as_deref() == Ok("zero") {
            let anchor = nav.anchor.as_ref().expect("capture required");
            for direction in [-1.0, 1.0] {
                let delta = direction * std::f64::consts::LN_2 / 32.0;
                let rung = rung_for_scale((ln_scale(winner) + delta).exp());
                let quantizer = QuantizerChoice::at(rung, nav.request.quant_lf)?;
                let (pixels, _) = nav.ctx.pixel_plan_for(
                    nav.request, quantizer, nav.enable_cfl, nav.structure_tier,
                    AnchorReuse::CoverAndCfl(anchor), None,
                )?;
                let (obs, _) = nav.evaluator.evaluate_owned_for_navigation(pixels, false)?;
                eprintln!("local12 {} {} {}", rung.get(), effective_scale(rung), obs.score);
            }
        }
    }
