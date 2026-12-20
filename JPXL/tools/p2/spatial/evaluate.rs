fn tile_score13(&mut self, plan: &jpxl_encode::vardct::PixelPlan, tiles: &[Tile13],
                    check: Option<&ValidatedPixelPlan>) -> f64 {
        assert!(self.alpha_linear.is_none());
        let geometry = plan.spatial.frame.geometry().expect("frame");
        let full = check.map(|p|self.renderer.render_linear_at_depth_with(
            p,self.bits_per_sample,self.executor).expect("oracle").2);
        let mut cores=Vec::with_capacity(tiles.len());
        for &t in tiles {
            let core=self.renderer.tile13(plan,&geometry,t,self.bits_per_sample).expect("tile");
            if let Some(rgb) = &full {
                for c in 0..3 {
                    for y in 0..64 {
                        let j=(t.y as usize+y)*geometry.width() as usize+t.x as usize;
                        for x in 0..64 {
                            assert_eq!(core[c][y*64+x].to_bits(),rgb[c][j+x].to_bits(),
                                       "tile {t:?}, {c} {x} {y}");
                        }
                    }
                }
            }
            cores.push(core);
        }
        pool13(&self.reference,tiles,cores)
    }
