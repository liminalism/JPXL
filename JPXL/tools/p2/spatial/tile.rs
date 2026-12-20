/// A rectangle in frame block coordinates, with exclusive upper bounds.
#[derive(Clone, Copy, Debug)]
pub struct Box13(pub u32, pub u32, pub u32, pub u32);

impl Box13 {
    pub fn block(r: &Rect, v: &VarblockDecision) -> Self {
        let (rows, cols) = v.transform.block_dims();
        let x = r.x0/8 + v.origin.bx();
        let y = r.y0/8 + v.origin.by();
        Self(x, y, x + cols as u32, y + rows as u32)
    }
    pub fn overlaps(self, b: Self) -> bool {
        self.0 < b.2 && b.0 < self.2 && self.1 < b.3 && b.1 < self.3
    }
    fn pad(self, frame: &VardctGeometry) -> Self {
        Self(self.0.saturating_sub(1),self.1.saturating_sub(1),
             (self.2+1).min(frame.width().div_ceil(8)),
             (self.3+1).min(frame.height().div_ceil(8)))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tile13 {
    pub x: u32, pub y: u32,
    pub weight: f64,
    pub halo: Box13, pub lf: Box13,
}

impl Tile13 {
    pub fn new(p: &PixelPlan, frame: &VardctGeometry, x: u32, y: u32, weight: f64) -> Self {
        assert!(x+64<=frame.width() && y+64<=frame.height() && x%16==0 && y%16==0);
        let halo = Box13(x/8,y/8,x/8+8,y/8+8).pad(frame);
        let mut lf = halo;
        for g in p.spatial.lf_groups.iter() {
            let r = frame.lf_group_rect(g.id).expect("source geometry");
            for v in g.blocks.iter() {
                let b = Box13::block(&r,v);
                if halo.overlaps(b) {
                    lf = Box13(lf.0.min(b.0),lf.1.min(b.1),lf.2.max(b.2),lf.3.max(b.3));
                }
            }
        }
        // Include every LF cell for large transforms, then the smoothing neighbors.
        Self { x,y,weight,halo,lf:lf.pad(frame) }
    }
}
