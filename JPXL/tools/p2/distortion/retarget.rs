{
    let weights = std::fs::read_to_string("weights").expect("lab model");
    let w: Vec<f64> = weights.split_whitespace().map(|x|x.parse().expect("model coefficient")).collect();
    let dot = |x:&[f64],start:usize| w[start]+x.iter().enumerate().map(|(i,t)|w[start+i+1]*t).sum::<f64>();
    let y0=dot(&a,0);
    let y1=dot(&b,0);
    let dx=ln_scale(other)-ln_scale(predicted);
    let slope=if dx>0.01 { ((y0-y1)/dx).clamp(0.35,2.0) } else {0.9};
    let mut z=a.clone();
    z.extend([y0,slope,(100.0-target_score).max(0.1).ln()]);
    let sigma=dot(&z,36).clamp(0.01,0.45);
    let k=std::env::var("P2_RISK").unwrap().parse::<f64>().unwrap();
    let drift=if std::env::var_os("P2_DRIFT").is_some() {
        let mp=f64::from(features.width)*f64::from(features.height)/1e6;
        let ramp=((target_score-80.0)/15.0).clamp(0.0,1.0);
        let short=if features.width.min(features.height)<=112 {1.0} else {0.0};
        (ramp*mp.sqrt()*(0.5+f64::from(features.flat_fraction))+short).min(2.0)
    } else {0.0};
    let desired=(100.0-target_score-drift).max(0.1).ln();
    let step=((y0-desired+k*sigma)/slope).clamp(-0.4,0.65);
    eprintln!("retarget {dt} {slope} {sigma} {step} {drift}");
    (rung_for_scale((ln_scale(predicted)+step).exp()),Some(slope))
}
