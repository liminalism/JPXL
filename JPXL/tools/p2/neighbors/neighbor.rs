// Diagnostic only. Capture the production anchor before discarding its
// unscored pixels. A positive offset is a finer quantizer.
fn neighbor(rung: Rung, offset: &str) -> Rung {
    match offset {
        "zero" => rung,
        "prev" => Rung::new(rung.get().saturating_sub(1)),
        "next" => Rung::new(rung.get().saturating_add(1)),
        _ => {
            let tick = offset.parse::<i32>().expect("signed sixteenth-octaves");
            assert!(matches!(tick.abs(), 1 | 2 | 4));
            rung_for_scale((ln_scale(rung) + f64::from(tick) * std::f64::consts::LN_2 / 16.).exp())
        }
    }
}

#[cfg(test)]
#[test]
fn adjacent_rungs_are_literal_and_octaves_change_effective_scale() {
    let center = Rung::for_global_scale(8192);
    assert_eq!(neighbor(center, "zero"), center);
    assert_eq!(neighbor(center, "prev").get()+1, center.get());
    assert_eq!(neighbor(center, "next").get(), center.get()+1);
    assert_eq!(neighbor(Rung::FLOOR, "prev"), Rung::FLOOR);
    assert_eq!(neighbor(Rung::TOP, "next"), Rung::TOP);
    for n in [-4, -2, -1, 1, 2, 4] {
        let observed = ln_scale(neighbor(center, &n.to_string())) - ln_scale(center);
        assert!((observed - f64::from(n)*std::f64::consts::LN_2/16.).abs() < 0.001);
    }
}
