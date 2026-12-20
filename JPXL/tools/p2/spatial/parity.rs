#[test]
fn tile13_native_core_matches_whole_frame() {
    use jpxl_encode::vardct::Tile13;
    let executor=jpxl_encode::EncodeExecutor::new(Default::default());
    for (w,h,gaborish) in [(256,80,false),(293,275,true),(2128,112,false)] {
        let frame=PreparedFrame::from_srgb8(w,h,&synthetic_rgb8(w,h,13)).unwrap();
        let request=fixed_quantizer_request(RestorationDecision{gaborish,epf_iters:1},
                                             EpfSharpnessMode::Uniform7);
        let pixels=plan_frame(&frame,&request).unwrap().pixels();
        let geom=pixels.geometry().unwrap();
        let mut renderer=PlanRenderer::new().unwrap();
        let (_,_,full)=renderer.render_linear_at_depth_with(&pixels,8,&executor).unwrap();
        for (x,y) in [(0,0),((w-64)&!15,(h-64)&!15),(if w>2048 {2016}else{48},16)] {
            let tile=Tile13::new(pixels.plan(),&geom,x,y,1.);
            let core=renderer.tile13(pixels.plan(),&geom,tile,8).unwrap();
            for c in 0..3 {
                for dy in 0..64 {
                    for dx in 0..64 {
                        assert_eq!(core[c][dy*64+dx].to_bits(),
                            full[c][(y as usize+dy)*w as usize+x as usize+dx].to_bits());
                    }
                }
            }
        }
    }
}
