// Produce both consumers of the renderer's full-resolution output while
// the same even-ended strip of depth-quantized linear RGB is still hot.
pub(crate) fn first_strip(
    src: [&[f32]; 3],
    w: usize,
    h: usize,
    xyb: &mut [Vec<f32>; 3],
    half: &mut [Vec<f32>; 3],
    executor: &dyn BandExecutor,
) {
    let full_len = w * BAND_ROWS;
    let half_len = pyramid::half(w) * (BAND_ROWS / 2);
    for plane in half.iter_mut() {
        crate::bands::zeroed_in_place(plane, pyramid::half(w)*pyramid::half(h));
    }
    let [a,b,c]=half;
    let [x,y,z]=xyb;
    let half_bands=mutable_bands(vec![a,b,c],half_len);
    let full_bands=mutable_bands(vec![x,y,z],full_len);
    assert_eq!(half_bands.len(),full_bands.len());
    executor.run(full_bands.len(),&|i| {
        let planes=src.map(|p| band_of(p,i,full_len));
        let rows=planes[0].len()/w;
        let outputs=half_bands.take(i).expect("one worker per strip");
        for (input,output) in planes.into_iter().zip(outputs) {
            pyramid::downscale_by_2(input,w,rows,output);
        }
        let mut outs=full_bands.take(i).expect("one worker per strip").into_iter();
        color::planes_to_positive_xyb(planes[0],planes[1],planes[2],
            outs.next().unwrap(),outs.next().unwrap(),outs.next().unwrap());
    });
}
