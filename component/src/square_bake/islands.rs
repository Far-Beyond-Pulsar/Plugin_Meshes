//! Which parts of a UV space are baked as one chart.

/// The boxes `[min u, min v, max u, max v]` joined where they overlap or
/// touch, and which each went into.
pub(super) fn islands(boxes: &[[f32; 4]]) -> (Vec<[f32; 4]>, Vec<usize>) {
    let mut islands = boxes.to_vec();
    let mut of: Vec<usize> = (0..boxes.len()).collect();
    loop {
        let before = islands.len();
        let mut order: Vec<usize> = (0..before).collect();
        order.sort_by(|&a, &b| islands[a][0].total_cmp(&islands[b][0]).then(a.cmp(&b)));
        let mut joined: Vec<[f32; 4]> = Vec::new();
        let mut open: Vec<usize> = Vec::new();
        let mut into = vec![0; before];
        for i in order {
            let mut it = islands[i];
            // Boxes that end before this one starts meet none that follows.
            open.retain(|&j| joined[j][2] >= it[0]);
            let found = open
                .iter()
                .copied()
                .find(|&j| joined[j][1] <= it[3] && it[1] <= joined[j][3]);
            into[i] = found.unwrap_or_else(|| {
                open.push(joined.len());
                joined.push(it);
                joined.len() - 1
            });
            let target = &mut joined[into[i]];
            it = *target;
            let new = islands[i];
            *target = [
                it[0].min(new[0]),
                it[1].min(new[1]),
                it[2].max(new[2]),
                it[3].max(new[3]),
            ];
        }
        of.iter_mut().for_each(|island| *island = into[*island]);
        let done = joined.len() == before;
        islands = joined;
        if done {
            return (islands, of);
        }
    }
}
