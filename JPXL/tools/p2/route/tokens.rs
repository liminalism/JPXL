// Experimental cache for pricing edges. Accepted merges still use P1's model.
#[derive(Clone, Debug)]
struct PriceCounts {
    counts: Vec<u64>,
    total: u64,
    bits: u64,
}

fn prepare_counts(values: &[(u32,u64)], configs: &[(u32,u32,u32)]) -> Option<Vec<PriceCounts>> {
    if configs.len() > 2 || std::env::var_os("P2_CACHE").is_none() {
        return None;
    }
    configs.iter().map(|&(a,b,c)| {
        let config = HybridUintConfig::new(a,b,c).ok()?;
        let mut out = PriceCounts { counts:Vec::new(), total:0, bits:0 };
        for &(value,count) in values {
            let t = config.tokenize(value).ok()?;
            let index = usize::try_from(t.token).ok()?;
            if index >= 256 { return None; }
            if index >= out.counts.len() { out.counts.resize(index+1,0); }
            *out.counts.get_mut(index)? += count;
            out.total += count;
            out.bits += count * u64::from(t.extra_bits);
        }
        Some(out)
    }).collect()
}

fn price_edge(a:&Cluster,b:&Cluster,configs:&[(u32,u32,u32)]) -> f64 {
    let (Some(left),Some(right))=(&a.cache,&b.cache) else {
        return best_config_with(&merge_values(&a.values,&b.values),configs).0;
    };
    let mut best=f64::INFINITY;
    for (x,y) in left.iter().zip(right) {
        let total=(x.total+y.total) as f64;
        let n=x.counts.len().max(y.counts.len());
        let mut entropy=0.0;
        for i in 0..n {
            let count=x.counts.get(i).copied().unwrap_or(0)+y.counts.get(i).copied().unwrap_or(0);
            if count!=0 {
                let v=count as f64;
                entropy += -v*(v/total).log2();
            }
        }
        let signal=HISTOGRAM_FIXED_BITS+HISTOGRAM_PER_SYMBOL_BITS*n as f64;
        best=best.min(entropy+(x.bits+y.bits) as f64+signal);
    }
    best
}
