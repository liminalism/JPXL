impl PlanRenderer {
    pub fn tile13(&mut self, plan: &jpxl_encode::vardct::PixelPlan,
        geometry: &VardctGeometry, tile: jpxl_encode::vardct::Tile13,
        bits: u32) -> Result<[Vec<f32>;3]> {
        use jpxl_encode::vardct::Box13;
        let spatial = &*plan.spatial;
        let quantized = &*plan.quantized;
        let Box13(x0,y0,x1,y1) = tile.halo;
        let (ox,oy) = (x0*8,y0*8);
        let width = (x1*8).min(geometry.width())-ox;
        let height = (y1*8).min(geometry.height())-oy;
        let dims = PlaneDims::new(width as usize,height as usize);
        let len = dims.len();
        let mut planes = self.scratch.take_planes(len);
        let (sw,sh) = block_grid(dims);
        let mut sigma = self.scratch.take_sigma(sw*sh);
        let executor = None;
        let decimate = false;
        let blocks_x = geometry.width().div_ceil(8) as usize;
        let blocks_y = geometry.height().div_ceil(8) as usize;
        let mut timings = RenderTimings::default();
        let millis = |_: std::time::Instant| 0;
        // INSERT_LF_MUL
        let Box13(l,t,r,b) = tile.lf;
        let (w,h) = (r-l,b-t);
        let mut lf: [Vec<f32>;3] = std::array::from_fn(|_|vec![0.;(w*h) as usize]);
        for ir in quantized.lf_groups.iter() {
            let rect = geometry.lf_group_rect(ir.id).expect("LF group");
            let (rx,ry) = (rect.x0/8,rect.y0/8);
            let grid = ir.lf.blocks();
            for c in 0..3 {
                let q = ir.lf.plane(c).expect("LF plane");
                for y in t.max(ry)..b.min(ry+grid.height) {
                    for x in l.max(rx)..r.min(rx+grid.width) {
                        let v = q[((y-ry)*grid.width+x-rx) as usize];
                        lf[c][((y-t)*w+x-l) as usize] =
                            lf_dequantize(v,lf_mul[c],spatial.lf.extra_precision);
                    }
                }
            }
        }
        let [xc,yc,bc] = &mut lf;
        for ((dx,dy),db) in xc.iter_mut().zip(yc.iter()).zip(bc) {
            let (vx,_,vb) = cfl_apply(*dx,*dy,*db,k_x_lf,k_b_lf);
            *dx=vx;
            *db=vb;
        }
        if spatial.lf.adaptive_smoothing {
            lf = jpxl_core::lf_smoothing::adaptive_smooth_lf(
                &lf[0],&lf[1],&lf[2],w,h,lf_mul)?;
        }
        let mut ws = WorkerScratch::default();
        let mut out = RenderedVarblock::empty();
        let mut covered = vec![false;sw*sh];
        // INSERT_CUSTOM
        for (group,ir) in spatial.lf_groups.iter().zip(quantized.lf_groups.iter()) {
            let rect = geometry.lf_group_rect(group.id).expect("LF group");
            let active: Vec<_> = group.blocks.iter().enumerate()
                .filter(|(_,v)| tile.halo.overlaps(Box13::block(&rect,v)))
                .map(|(i,_)| i).collect();
            if active.is_empty() { continue; }
            // INSERT_IDCT
            for &i in &active {
                render_one(i,&mut out,&mut ws)?;
                for &(i,value) in &out.sigma {
                    let x = i%blocks_x;
                    let y = i/blocks_x;
                    if (x0 as usize..x1 as usize).contains(&x)
                        && (y0 as usize..y1 as usize).contains(&y) {
                        let j = (y-y0 as usize)*sw + x-x0 as usize;
                        assert!(!covered[j]);
                        covered[j] = true;
                        sigma[j] = value;
                    }
                }
                for (c,block) in out.samples.iter().enumerate() {
                    for row in 0..block.rows() {
                        let y = (out.y0 + row as u32).wrapping_sub(oy);
                        if y>=height { continue; }
                        for col in 0..block.cols() {
                            let x = (out.x0 + col as u32).wrapping_sub(ox);
                            if x<width { planes[c][(y*width+x) as usize] = block.at(col,row); }
                        }
                    }
                }
            }
        }
        assert!(covered.into_iter().all(|v|v));
        let (blocks_x,blocks_y)=(sw,sh);
        let classifier = match self.depth.take() {
            Some(d) if d.bits==bits => d,
            _=>DepthClassifier::new(bits),
        };
        let output_mode = RenderOutput::LinearAtDepth(&classifier);
        // INSERT_RESTORE
        self.depth=Some(classifier);
        self.scratch.sigma=sigma;
        let mut core: [Vec<f32>;3]=std::array::from_fn(|_|Vec::with_capacity(4096));
        for c in 0..3 {
            for y in tile.y-oy..tile.y-oy+64 {
                let i = (y*width + tile.x-ox) as usize;
                core[c].extend_from_slice(&planes[c][i..i+64]);
            }
        }
        self.scratch.planes=planes;
        Ok(core)
    }
}
