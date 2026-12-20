use jpxl_encode::vardct::{Box13,Tile13,PixelPlan};

impl CandidateSearchContext<'_> {
    pub(crate) fn tiles13(&self, p:&PixelPlan, g:&VardctGeometry) -> (usize,Vec<Tile13>) {
        fn grid(n:u32) -> Vec<u32> {
            if n<64 { return vec![]; }
            let mut xs:Vec<_>=(0..n).step_by(64).map(|v|v.min((n-64)&!15)).collect();
            xs.dedup();
            xs
        }
        let xs=grid(g.width());
        let ys=grid(g.height());
        let m=xs.len()*ys.len();
        if m<=3 { return (m,vec![]); }
        let k=if m<=16 || u64::from(g.width())*u64::from(g.height())<65536 {
            2
        } else if m<=128 {4} else {8};
        let mut order=Vec::with_capacity(m);
        for y in ys {
            for &x in &xs {
                let mut v=0f64;
                for j in y/8..y/8+8 {
                    for i in x/8..x/8+8 {
                        let a=self.atlas.atom(i,j).expect("core inside atlas");
                        v+=f64::from(a.variance_xyb[1].sqrt()+a.dynamic_range_y);
                    }
                }
                order.push((v,x,y));
            }
        }
        order.sort_by(|a,b|a.0.total_cmp(&b.0));
        let tiles=(0..k).map(|i| {
            let start=m*i/k;
            let n=m*(i+1)/k-start;
            let index=start+if i+1==k {2*n/3} else {n/2};
            let (_,x,y)=order[index];
            Tile13::new(p,g,x,y,n as f64/m as f64)
        }).collect();
        (m,tiles)
    }

    // Sparse coefficients never enter validation, pricing or emission. The
    // rendering path reads only covered cells and checks complete patch coverage.
    pub(crate) fn sparse13(&mut self, request:&EncodeRequest, q:QuantizerChoice,
        cfl:bool, tier:EntropySearch, anchor:&StructuralAnchor, tiles:&[Tile13])
        -> Result<(PixelPlan,usize,usize)> {
        let mut partial=anchor.clone();
        let mut selected=0;
        let mut total=0;
        for (_,_,rect,blocks) in &mut partial.groups {
            total+=blocks.len();
            let keep:Vec<_>=blocks.iter().filter(|vb| {
                let b=Box13::block(rect,vb);
                tiles.iter().any(|tile| tile.lf.overlaps(b))
            }).cloned().collect();
            selected+=keep.len();
            *blocks=crate::PlannedVarblocks::Shared(keep.into());
        }
        let (p,_)=crate::build_pixel_plan(self.frame,self.atlas,request,q,cfl,
            Some(self.transform_frame),&mut self.fwd_cache,tier,None,
            AnchorReuse::CoverAndCfl(&partial),None,&mut self.quant_workspace)?;
        Ok((p,selected,total))
    }
}
