use super::*;

/// The numbers of [`HostList::epoch`].
pub(crate) fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> =
    std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records.
#[cfg(feature = "diagnostics")]
pub(crate) static SPLIT: [std::sync::atomic::AtomicU64; 16] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
#[cfg(feature = "diagnostics")]
static FLUSHES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts into [`SPLIT`].
#[cfg(feature = "diagnostics")]
pub(crate) struct Split(std::cell::Cell<std::time::Instant>);

#[cfg(feature = "diagnostics")]
impl Split {
    pub(crate) fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    pub(crate) fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    pub(crate) fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add(
            (now - self.0.replace(now)).as_nanos() as u64,
            Ordering::Relaxed,
        );
    }
}

/// The split of the preparing, per frame, for the frame-rate line.
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let ms: Vec<f64> = SPLIT
        .iter()
        .map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames)
        .collect();
    let f: Vec<f64> = FLUSHES
        .iter()
        .map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    let e: Vec<f64> = crate::watch::early_asks()
        .iter()
        .map(|&n| n as f64 / frames)
        .collect();
    let a: Vec<f64> = crate::watch::asks()
        .iter()
        .map(|&n| n as f64 / frames)
        .collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT
        .iter()
        .map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames)
        .collect();
    let s: Vec<f64> = crate::shadow::send_stats()
        .iter()
        .map(|&n| n as f64 / frames)
        .collect();
    tracing::info!(
        "preparing per frame, the submitting thread: {:.1} ms asking the write watch ({:.1} of them finding what to ask), {:.1} putting the title's bytes under flights' \
         writes, {:.1} in the lists' steps (refreshes {:.1} in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on \
         several threads, {:.1} one at a time in {:.0} before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies in the \
         card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the submission lock, {:.1} \
         planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is swept; at the end {:.1} waiting \
         for the heaps' records; asked early by a thread of its own {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
        e[0],
        e[1] / 1e3,
    );
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    crate::watch::stamp_line(frames);
    let c: Vec<f64> = crate::shadow::SKIP_CHECKED
        .iter()
        .map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    if c[0] > 0.0 {
        tracing::info!(
            "refreshes left out as copying nothing, checked per frame (VICTORY_REFRESH_CHECK=1): {:.0}, {:.1} MB compared, {:.1} blocks \
             found differing, {:.2} said stale; {:.1} left out by stamps where the journal would not have, {:.2} of them differing",
            c[0],
            c[1] / 1048576.0,
            c[2],
            c[3],
            c[4],
            c[5],
        );
    }
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close, {:.1} where they were \
         submitted (@coming_at_submit)",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
        aside::WAITED_SUBMIT.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
pub(crate) struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    textures: std::collections::HashSet<usize>,
    /// Those due ([`Batch::refresh_textures`]).
    pub(crate) due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    pub(crate) placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    pub(crate) fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    ahead: ByCopy<(usize, usize)>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// With [`one_walk`], after [`Batch::refresh_walked`]: per copy, what was
    /// refreshed in front of the steps or found fresh there, which the steps
    /// need not refresh again until title memory is written.
    walked: Option<Walked>,
    /// With stamps ([`crate::watch::stamps_on`]): the submission's standing
    /// asking, by which a refresh its copy's stamp holds is left out
    /// ([`crate::shadow::Shadow::fresh`]).
    fresh: Option<crate::watch::Standing>,
}

/// Whether a submission's steps are walked once for what it asks about and
/// what it refreshes in front of them, and its copies' stamps looked at once
/// a copy (`VICTORY_ONE_WALK=0`: walked for each, and the stamps looked at
/// for each refresh step, in front and again in the lists' steps).
pub(crate) fn one_walk() -> bool {
    crate::toggled!("VICTORY_ONE_WALK")
}

/// What a submission's steps refresh, per copy, gathered in one walk over
/// them ([`Batch::gather`]).
#[derive(Default)]
pub(crate) struct Walked {
    /// Where each copy (by address) is in `copies`.
    index: ByCopy<usize>,
    copies: Vec<Walk>,
    /// Textures to bring up to date in front of the steps ([`wide_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// A copy as a submission's steps refresh it.
struct Walk {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span of all its refreshes, if the submission's asking asks about
    /// it ([`crate::shadow::Shadow::asked_ahead`]); empty for none yet.
    asked: Option<(usize, usize)>,
    /// What is refreshed in front of the steps, as [`front_spans`] has it:
    /// its refreshes up to its first write by shaders in each part.
    front: (usize, usize),
    /// The part that last gave it to shaders (0: none).
    given: u32,
}

impl Walked {
    /// Where `shadow` is in `copies`, put there if it was not.
    fn place(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> usize {
        let copies = &mut self.copies;
        *self
            .index
            .entry(std::sync::Arc::as_ptr(shadow) as usize)
            .or_insert_with(|| {
                copies.push(Walk {
                    shadow: shadow.clone(),
                    asked: shadow.asked_ahead().then_some((usize::MAX, 0)),
                    front: (usize::MAX, 0),
                    given: 0,
                });
                copies.len() - 1
            })
    }

    /// A refresh of `[from, to)` of the copy at `i`, in part `part`: as the
    /// asking takes it, and as [`front_spans`] takes it.
    fn refreshed(&mut self, i: usize, from: usize, to: usize, part: u32) {
        let c = &mut self.copies[i];
        if let Some(asked) = &mut c.asked {
            *asked = (asked.0.min(from), asked.1.max(to));
        }
        if c.given != part {
            c.front = (c.front.0.min(from), c.front.1.max(to));
        }
    }

    /// The ranges the submission's asking asks about, a copy each.
    pub(crate) fn asked(&self) -> Vec<(usize, usize)> {
        self.copies
            .iter()
            .filter_map(|c| c.asked.filter(|a| a.0 < a.1))
            .collect()
    }

    /// Whether `[from, to)` of the copy at `key` lies in what is done in
    /// front of the steps.
    fn holds(&self, key: usize, from: usize, to: usize) -> bool {
        self.index.get(&key).is_some_and(|&i| {
            let (a, b) = self.copies[i].front;
            a <= from && to <= b
        })
    }
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
pub(crate) fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0")
            && wide_refresh()
            && crate::watch::light()
    })
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
pub(crate) fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes()
        && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    // (Copy, from, to), in the order they come, and the part that gave it to
    // shaders last.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
const WIDE_PLAN_STEPS: usize = 4096;

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
struct ListFront {
    /// The copies it touches, in the order of their first touch, each with
    /// the span its refreshes cover before the list's first write of it by
    /// shaders (`usize::MAX, 0`: none) and whether it writes it: what
    /// [`join_fronts`] takes.
    copies: Vec<(usize, usize, usize, bool)>,
    /// A copy the list refreshes, by address.
    shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// The textures to bring up to date, in order.
    textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]).
fn list_front(steps: &[Step], textures: bool) -> ListFront {
    let mut shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)> = Vec::new();
    let mut staged: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
    let mut refreshed: ByCopy<()> = ByCopy::default();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if refreshed.insert(key, ()).is_none() {
                shadows.push((key, shadow.clone()));
            }
            Some(Touch::Refresh(key, *from, *from + *len))
        }
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
        Step::Texture(upload) if textures => {
            staged.push(upload.staging.clone());
            None
        }
        _ => None,
    });
    let copies = fold_touches(touches);
    ListFront {
        copies,
        shadows,
        textures: staged,
    }
}

/// Touches of one list, per copy in the order of their first touch: the span
/// of its refreshes before its first write, and whether it is written.
fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize, bool)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        // (Most come several times on end.)
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// [`front_spans`] of the lists whose parts are `lists` ([`fold_touches`]), a
/// new part of the submission beginning at each of `parts`: the same spans,
/// in the same order (`front_tests`).
fn join_keys<'a>(
    lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>,
    parts: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            // What the list refreshes before it writes the copy counts unless
            // an earlier list of this part gave the copy to shaders.
            if given[i] != part && from < to {
                (spans[i].1, spans[i].2) = (spans[i].1.min(from), spans[i].2.max(to));
            }
            if written {
                given[i] = part;
            }
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// [`join_keys`] of the lists' parts, with their copies.
fn join_fronts(
    fronts: &[ListFront],
    parts: &[usize],
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    let mut shadows: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
    for front in fronts {
        for (key, shadow) in &front.shadows {
            shadows.entry(*key).or_insert_with(|| shadow.clone());
        }
    }
    join_keys(fronts.iter().map(|f| f.copies.as_slice()), parts)
        .into_iter()
        .filter_map(|(key, from, to)| Some((shadows.remove(&key)?, from, to)))
        .collect()
}

#[cfg(test)]
mod front_tests {
    use super::{Touch, fold_touches, front_spans, join_keys};

    /// Random submissions of lists (refreshes and shaders' writes of a few
    /// copies, new parts now and then): each list folded on its own and the
    /// folds joined in order give what the whole submission's touches give,
    /// span for span, in the same order (renderer port #6's planning).
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written.
    #[allow(dead_code)]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans
        .into_iter()
        .filter(|(_, s)| s.2)
        .map(|(copy, (from, to, _))| (copy, from, to))
        .collect()
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, split, written_spans};

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    /// The one walk ([`super::Walked`]) takes from the same steps what
    /// `front_spans` takes, a copy each, and for the asking the span of all
    /// of a copy's refreshes.
    #[test]
    fn one_walk_takes_what_front_spans_and_the_asking_take() {
        use super::Walked;
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let steps = || {
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
        };
        // Copies 1 to 4 (never read: nothing is refreshed here).
        let copies: Vec<_> = (0..5)
            .map(|k| {
                crate::shadow::Shadow::unbacked(
                    0x1000_0000 * (k + 1),
                    std::ptr::null_mut(),
                    0x1000,
                    false,
                )
            })
            .collect();
        let mut walked = Walked::default();
        let mut part = 1;
        for step in steps() {
            match step {
                Refresh(k, from, to) => {
                    let i = walked.place(&copies[k]);
                    walked.refreshed(i, from, to, part);
                }
                Write(k) => {
                    let i = walked.place(&copies[k]);
                    walked.copies[i].given = part;
                }
                Part => part += 1,
                Title | Nothing => {}
            }
        }
        let key = |k: usize| std::sync::Arc::as_ptr(&copies[k]) as usize;
        let mut front: Vec<_> = walked
            .copies
            .iter()
            .filter(|c| c.front.0 < c.front.1)
            .map(|c| {
                (
                    (1..5)
                        .find(|&k| std::sync::Arc::ptr_eq(&c.shadow, &copies[k]))
                        .unwrap(),
                    c.front.0,
                    c.front.1,
                )
            })
            .collect();
        front.sort_unstable();
        assert_eq!(front, front_spans(steps().into_iter()));
        let mut asked = walked.asked();
        asked.sort_unstable();
        assert_eq!(asked, [(0, 5), (0, 9), (0, 100), (1, 2)]);
        // What is done in front holds the ranges inside it, and no other.
        assert!(
            walked.holds(key(1), 12, 40)
                && !walked.holds(key(1), 0, 100)
                && !walked.holds(key(3), 1, 2)
        );
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        // Lists c and e are in neither half's order: they go with the first.
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| {
            order.iter().map(|&i| lists[i]).collect::<String>()
        };
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
pub(crate) fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh()
    })
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh()
    })
}

fn parallel_gather_on() -> bool {
    crate::live_off!(
        crate::switch::LiveFlag::ParallelGather,
        "VICTORY_PARALLEL_GATHER"
    )
}

#[derive(Default)]
struct ListWalk {
    copies: Vec<(
        std::sync::Arc<crate::shadow::Shadow>,
        (usize, usize),
        (usize, usize),
        bool,
    )>,
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
}

fn walk_list_steps(steps: &[Step], textures: bool) -> ListWalk {
    let mut index: ByCopy<usize> = ByCopy::default();
    let mut seen_tex: ByCopy<()> = ByCopy::default();
    let mut out = ListWalk::default();
    let mut last = usize::MAX;
    for step in steps {
        match step {
            Step::Refresh(shadow, at, len) => {
                let to = *at + *len;
                let i = match out.copies.get(last) {
                    Some(c) if std::sync::Arc::ptr_eq(&c.0, shadow) => last,
                    _ => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        *index.entry(key).or_insert_with(|| {
                            out.copies.push((
                                shadow.clone(),
                                (usize::MAX, 0),
                                (usize::MAX, 0),
                                false,
                            ));
                            out.copies.len() - 1
                        })
                    }
                };
                last = i;
                let entry = &mut out.copies[i];
                entry.1 = (entry.1.0.min(*at), entry.1.1.max(to));
                if !entry.3 {
                    entry.2 = (entry.2.0.min(*at), entry.2.1.max(to));
                }
            }
            Step::GpuWrite(shadow, ..) => {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let i = *index.entry(key).or_insert_with(|| {
                    out.copies
                        .push((shadow.clone(), (usize::MAX, 0), (usize::MAX, 0), false));
                    out.copies.len() - 1
                });
                out.copies[i].3 = true;
            }
            Step::Texture(upload) if textures => {
                let key = std::sync::Arc::as_ptr(&upload.staging) as usize;
                if seen_tex.insert(key, ()).is_none() {
                    out.due.push(upload.staging.clone());
                }
            }
            _ => {}
        }
    }
    out
}

impl Batch {
    pub(crate) fn add(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        // Done in front, or found fresh there ([`one_walk`]).
        if let Some(walked) = &self.walked
            && walked.holds(key, address, end)
        {
            return;
        }
        // (Ahead of the table: with stamps nearly all of them are fresh.)
        if let Some(standing) = &self.fresh
            && shadow.fresh(address, len, standing)
        {
            return;
        }
        if self
            .ahead
            .get(&key)
            .is_some_and(|&(from, to)| from <= address && end <= to)
        {
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    pub(crate) fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            self.ahead
                .remove(&(std::sync::Arc::as_ptr(shadow) as usize));
        }
        let Some(at) = self
            .index
            .remove(&(std::sync::Arc::as_ptr(shadow) as usize))
        else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index
                .insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
            SPLIT[10].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    pub(crate) fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures
            .insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    pub(crate) fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.walked = None;
        self.textures.clear();
    }

    /// The one walk over the steps of `runs` ([`one_walk`]), a new part of
    /// the submission beginning at each of `parts`, made before the
    /// submission's asking: per copy, the span its refreshes ask about and
    /// what is refreshed in front of the steps; and the textures due.
    ///
    /// With `VICTORY_PARALLEL_GATHER=1` (`@parallel_gather=1`, live, default
    /// OFF), collapses each list's steps in parallel on `victory-wide` when
    /// `runs.len() >= 2` and total steps >= 512, then merges the compact
    /// per-list summaries in exact submission order.
    pub(crate) fn gather(&mut self, runs: &[&HostList], parts: &[usize]) -> Walked {
        if parallel_gather_on() && wide_refresh() && runs.len() >= 2 {
            let total_steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
            if total_steps >= 512 {
                #[derive(Clone, Copy)]
                struct Lists(*const *const HostList, usize);
                // SAFETY: `runs` and all referenced `HostList`s outlive `wide_each`.
                unsafe impl Send for Lists {}
                unsafe impl Sync for Lists {}
                let lists: Vec<*const HostList> =
                    runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
                let at = Lists(lists.as_ptr(), lists.len());
                let results: std::sync::Arc<Vec<std::sync::Mutex<Option<ListWalk>>>> =
                    std::sync::Arc::new(
                        (0..runs.len())
                            .map(|_| std::sync::Mutex::new(None))
                            .collect(),
                    );
                let out = results.clone();
                let textures = wide_textures();
                crate::shadow::wide_each(runs.len(), move |n| {
                    let at = at;
                    // SAFETY: `n < at.1` and `list` is live for the duration of `wide_each`.
                    let list = unsafe { &**at.0.add(n) };
                    debug_assert!(n < at.1);
                    let walk = walk_list_steps(&list.deferred().copies, textures);
                    *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(walk);
                });
                drop(lists);
                let mut walked = Walked::default();
                let mut part = 1u32;
                for (n, slot) in results.iter().enumerate() {
                    if parts.contains(&n) {
                        part += 1;
                    }
                    let Some(lw) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                        continue;
                    };
                    for (shadow, asked_span, front_span, wrote) in lw.copies {
                        let i = walked.place(&shadow);
                        let c = &mut walked.copies[i];
                        if let Some(asked) = &mut c.asked
                            && asked_span.0 < asked_span.1
                        {
                            *asked = (asked.0.min(asked_span.0), asked.1.max(asked_span.1));
                        }
                        if c.given != part && front_span.0 < front_span.1 {
                            c.front = (c.front.0.min(front_span.0), c.front.1.max(front_span.1));
                        }
                        if wrote {
                            c.given = part;
                        }
                    }
                    for staging in lw.due {
                        if self.texture_due(&staging) {
                            walked.due.push(staging);
                        }
                    }
                }
                return walked;
            }
        }
        let mut walked = Walked::default();
        let mut part = 1;
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            // The copy of the refresh before (most come several times on end).
            let mut last = usize::MAX;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        let i = match walked.copies.get(last) {
                            Some(c) if std::sync::Arc::ptr_eq(&c.shadow, shadow) => last,
                            _ => walked.place(shadow),
                        };
                        last = i;
                        walked.refreshed(i, *at, *at + *len, part);
                    }
                    Step::GpuWrite(shadow, ..) => {
                        let i = walked.place(shadow);
                        walked.copies[i].given = part;
                    }
                    Step::Texture(upload) if wide_textures() => {
                        if self.texture_due(&upload.staging) {
                            walked.due.push(upload.staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        walked
    }

    /// [`Batch::refresh_front`] from the one walk ([`Batch::gather`]): each
    /// copy's stamp is looked at once, for all it refreshes in front, and
    /// what the steps would refresh of it there is known done.
    pub(crate) fn refresh_walked(&mut self, mut walked: Walked) {
        let fresh = crate::watch::stamps_on().then(crate::watch::standing);
        let due = std::mem::take(&mut walked.due);
        let mut spans = Vec::new();
        for c in &walked.copies {
            let (from, to) = c.front;
            if from >= to {
                continue;
            }
            if let Some(standing) = &fresh
                && c.shadow.fresh(from, to - from, standing)
            {
                continue;
            }
            spans.push((c.shadow.clone(), from, to));
        }
        self.front = true;
        self.fresh = fresh;
        self.walked = Some(walked);
        self.refresh_spans_do(spans, due);
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    pub(crate) fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        let mut planning = crate::timeline::span("refreshes in front: the steps gathered");
        let mut due = Vec::new();
        let fresh = crate::watch::stamps_on().then(crate::watch::standing);
        // Renderer port #6: each list's part made on the threads beside, and
        // joined here in order (`list_front`, `join_fronts`): one submission
        // a frame has most of the frame's steps, 3-6 ms of this alone (run
        // guard-4).
        let steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
        if crate::watch::port_guard_plan() && runs.len() >= 2 && steps >= WIDE_PLAN_STEPS {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive the call, which waits for every job.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> =
                runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let fronts: std::sync::Arc<Vec<std::sync::Mutex<Option<ListFront>>>> =
                std::sync::Arc::new(
                    (0..runs.len())
                        .map(|_| std::sync::Mutex::new(None))
                        .collect(),
                );
            let out = fronts.clone();
            let textures = wide_textures();
            crate::shadow::wide_each(runs.len(), move |n| {
                let at = at;
                // SAFETY: as above; a list's deferred steps are behind its lock.
                let list = unsafe { &**at.0.add(n) };
                debug_assert!(n < at.1);
                let front = list_front(&list.deferred().copies, textures);
                *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(front);
            });
            drop(lists);
            planning.next("refreshes in front: the spans");
            let fronts: Vec<ListFront> = fronts
                .iter()
                .map(|m| {
                    m.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                        .unwrap_or_default()
                })
                .collect();
            for front in &fronts {
                for staging in &front.textures {
                    if self.texture_due(staging) {
                        due.push(staging.clone());
                    }
                }
            }
            let spans = join_fronts(&fronts, parts);
            self.refresh_spans(spans, due, planning);
            return;
        }
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                touches.push(Touch::Part);
            }
            let mut last = 0;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        if let Some(standing) = &fresh
                            && shadow.fresh(*at, *len, standing)
                        {
                            continue;
                        }
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if key != last {
                            copies.entry(key).or_insert_with(|| shadow.clone());
                            last = key;
                        }
                        touches.push(Touch::Refresh(key, *at, *at + *len));
                    }
                    Step::GpuWrite(shadow, ..) => {
                        touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize))
                    }
                    Step::Texture(upload) if wide_textures() => {
                        if self.texture_due(&upload.staging) {
                            due.push(upload.staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        planning.next("refreshes in front: the spans");
        let spans: Vec<_> = front_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.remove(&key)?, from, to)))
            .collect();
        self.fresh = fresh;
        self.refresh_spans(spans, due, planning);
    }

    /// The rest of [`Batch::refresh_front`]: `spans` brought up to date in
    /// front, and the textures `due`.
    fn refresh_spans(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        planning: crate::timeline::Span,
    ) {
        planning.end();
        self.front = true;
        for (shadow, from, to) in &spans {
            self.ahead
                .insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        self.refresh_spans_do(spans, due);
    }

    /// Whether unchanged refresh spans are filtered out (in parallel when many)
    /// BEFORE `ask_ahead()` / `GetWriteWatch` asking (Dark-Victory `4ecf4d9`).
    /// Default OFF (`@drop_noop_refresh=1` or `VICTORY_DROP_NOOP_REFRESH=1`).
    fn drop_noop_refresh_on() -> bool {
        crate::live_off!(
            crate::switch::LiveFlag::DropNoopRefresh,
            "VICTORY_DROP_NOOP_REFRESH"
        )
    }

    /// Drops refresh spans already known to copy nothing before `ask_ahead()`
    /// asks the kernel or workers are woken (in parallel when > 256).
    fn drop_noop(spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>) {
        if spans.is_empty() {
            return;
        }
        const PARALLEL: usize = 256;
        const GROUP: usize = 64;
        #[cfg(feature = "diagnostics")]
        let all = spans.len();
        if spans.len() > PARALLEL {
            use std::sync::atomic::AtomicBool;
            let shared = std::sync::Arc::new(std::mem::take(spans));
            let keep: std::sync::Arc<Vec<AtomicBool>> =
                std::sync::Arc::new((0..shared.len()).map(|_| AtomicBool::new(false)).collect());
            {
                let (shared, keep) = (shared.clone(), keep.clone());
                crate::shadow::wide_chunks(shared.len(), GROUP, move |range| {
                    for i in range {
                        let (shadow, from, to) = &shared[i];
                        keep[i].store(!shadow.nothing_new(*from, *to - *from), Ordering::Relaxed);
                    }
                });
            }
            let mut out = Vec::with_capacity(shared.len());
            for (i, span) in std::sync::Arc::try_unwrap(shared)
                .unwrap_or_else(|shared| (*shared).clone())
                .into_iter()
                .enumerate()
            {
                if keep[i].load(Ordering::Relaxed) {
                    out.push(span);
                }
            }
            *spans = out;
        } else {
            spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
        }
        #[cfg(feature = "diagnostics")]
        FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
    }

    /// Of [`Batch::refresh_front`]: `spans` (copy, from, to) and the textures
    /// `due` are brought up to date, on several threads.
    fn refresh_spans_do(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
    ) {
        #[cfg(feature = "diagnostics")]
        {
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        }
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless they are very
        // many: then beside the others (or dropped in parallel ahead of
        // `ask_ahead()` under `@drop_noop_refresh=1`).
        const FEW: usize = 256;
        let mut spans = spans;
        let batch = crate::watch::refresh_batch();
        let drop_noop = Self::drop_noop_refresh_on();
        // (Renderer port #6: on the threads beside, whatever their number.)
        let many =
            spans.len() > FEW || crate::watch::port_guard_plan() && spans.len() + due.len() >= 4;
        if batch {
            let _known = crate::timeline::span("refreshes in front: batched no-op filter");
            let all = spans.len();
            if all <= FEW {
                let mut to_register = Vec::new();
                {
                    let journal = crate::watch::read_journal();
                    spans.retain(|(shadow, from, to)| {
                        !shadow.nothing_new_with(&journal, *from, *to - *from, &mut to_register)
                    });
                }
                if !to_register.is_empty() {
                    crate::shadow::Shadow::register_stamps(to_register);
                }
            } else {
                use std::sync::atomic::AtomicBool;
                let shared = std::sync::Arc::new(std::mem::take(&mut spans));
                let nothing: std::sync::Arc<Vec<AtomicBool>> =
                    std::sync::Arc::new((0..all).map(|_| AtomicBool::new(false)).collect());
                {
                    let (shared, nothing) = (shared.clone(), nothing.clone());
                    crate::shadow::wide_chunks(all, 64, move |range| {
                        let mut to_register = Vec::new();
                        {
                            let journal = crate::watch::read_journal();
                            for i in range {
                                let (shadow, from, to) = &shared[i];
                                if shadow.nothing_new_with(
                                    &journal,
                                    *from,
                                    *to - *from,
                                    &mut to_register,
                                ) {
                                    nothing[i].store(true, Ordering::Relaxed);
                                }
                            }
                        }
                        if !to_register.is_empty() {
                            crate::shadow::Shadow::register_stamps(to_register);
                        }
                    });
                }
                spans = std::sync::Arc::try_unwrap(shared).unwrap_or_else(|s| (*s).clone());
                let mut at = 0;
                spans.retain(|_| {
                    let keep = !nothing[at].load(Ordering::Relaxed);
                    at += 1;
                    keep
                });
            }
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        } else if drop_noop {
            let _known = crate::timeline::span("refreshes in front: drop no-op spans");
            Self::drop_noop(&mut spans);
        } else if !many {
            let _known = crate::timeline::span("refreshes in front: those known to copy nothing");
            #[cfg(feature = "diagnostics")]
            let all = spans.len();
            spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        }
        let ahead = spans.len() > 1;
        if ahead {
            let ranges: Vec<(usize, usize)> = spans
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
        }
        #[cfg(feature = "diagnostics")]
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        crate::shadow::wide_each(spans.len() + due.len(), move |i| {
            // The textures first: they are the longer pieces.
            let Some(i) = i.checked_sub(due.len()) else {
                due[i].refresh();
                return;
            };
            let (shadow, from, to) = &spans[i];
            if !batch && !drop_noop && many && shadow.nothing_new(*from, *to - *from) {
                #[cfg(feature = "diagnostics")]
                FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                return;
            }
            Self::update(shadow, *from, *to);
        });
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2]
            .map(|i| PREPARING[i].load(Ordering::Relaxed))
            .iter()
            .zip(before)
            .map(|(now, was)| now.saturating_sub(was))
            .collect::<Vec<_>>();
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    pub(crate) fn refresh_ahead(
        &mut self,
        runs: &[&HostList],
        taken: impl Fn(&HostList, usize) -> bool,
    ) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => {
                        Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)
                    }
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        for (shadow, from, to) in &due {
            self.ahead
                .insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_each(due.len(), move |i| {
            let (shadow, from, to) = &due[i];
            if !shadow.nothing_new(*from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(
            summed.saturating_sub(started.elapsed().as_micros() as u64),
            Ordering::Relaxed,
        );
        #[cfg(feature = "diagnostics")]
        {
            let ns = began.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// The fills noted are done.
    pub(crate) fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    pub(crate) fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(
            summed.saturating_sub(started.elapsed().as_micros() as u64),
            Ordering::Relaxed,
        );
    }

    pub(crate) fn flush(&mut self) {
        self.refresh_textures();
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        }
    }

    fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        // Renderer port #6: looked at on the threads beside, below.
        let beside =
            light && crate::watch::port_guard_plan() && wide_refresh() && self.refreshes.len() >= 4;
        let drop_noop = light && Self::drop_noop_refresh_on();
        if drop_noop {
            let started = std::time::Instant::now();
            Self::drop_noop(&mut self.refreshes);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        } else if light && self.refreshes.len() <= FEW && !beside {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let all = self.refreshes.len();
            if crate::watch::refresh_batch() {
                let mut to_register = Vec::new();
                {
                    let journal = crate::watch::read_journal();
                    self.refreshes.retain(|(shadow, from, to)| {
                        !shadow.nothing_new_with(&journal, *from, *to - *from, &mut to_register)
                    });
                }
                if !to_register.is_empty() {
                    crate::shadow::Shadow::register_stamps(to_register);
                }
            } else {
                self.refreshes
                    .retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            }
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            if light {
                // A number to a free thread, not a job to each copy.
                let refreshes = std::mem::take(&mut self.refreshes);
                if crate::watch::refresh_batch() {
                    const CHUNK: usize = 32;
                    let check_noop = !drop_noop && (refreshes.len() > FEW || beside);
                    crate::shadow::wide_chunks(refreshes.len(), CHUNK, move |range| {
                        if !check_noop {
                            for i in range {
                                let (shadow, from, to) = &refreshes[i];
                                Self::update(shadow, *from, *to);
                            }
                            return;
                        }
                        let mut dirty = [0usize; CHUNK];
                        let mut dirty_n = 0usize;
                        let mut to_register = Vec::new();
                        #[cfg(feature = "diagnostics")]
                        let mut skipped = 0u64;
                        {
                            let journal = crate::watch::read_journal();
                            for i in range {
                                let (shadow, from, to) = &refreshes[i];
                                let noop = shadow.nothing_new_with(
                                    &journal,
                                    *from,
                                    *to - *from,
                                    &mut to_register,
                                );
                                #[cfg(feature = "diagnostics")]
                                if noop {
                                    skipped += 1;
                                }
                                if !noop {
                                    dirty[dirty_n] = i;
                                    dirty_n += 1;
                                }
                            }
                        }
                        if !to_register.is_empty() {
                            crate::shadow::Shadow::register_stamps(to_register);
                        }
                        #[cfg(feature = "diagnostics")]
                        if skipped > 0 {
                            FLUSHES[2].fetch_add(skipped, Ordering::Relaxed);
                        }
                        for &i in &dirty[..dirty_n] {
                            let (shadow, from, to) = &refreshes[i];
                            Self::update(shadow, *from, *to);
                        }
                    });
                } else {
                    crate::shadow::wide_each(refreshes.len(), move |i| {
                        let (shadow, from, to) = &refreshes[i];
                        if !drop_noop
                            && (refreshes.len() > FEW || beside)
                            && shadow.nothing_new(*from, *to - *from)
                        {
                            #[cfg(feature = "diagnostics")]
                            FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        Self::update(shadow, *from, *to);
                    });
                }
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| {
                        Box::new(move || Self::update(&shadow, from, to))
                            as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(
                summed.saturating_sub(started.elapsed().as_micros() as u64),
                Ordering::Relaxed,
            );
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = read(src, dst, len)
        || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::MoveUs,
        moved.elapsed().as_micros() as u64,
    );
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::SparseUs,
        sparse.elapsed().as_micros() as u64,
    );
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .saturating_sub(at as usize)
            .min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
pub(crate) fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    dst.fill(0);
    let (start, len) = (src as usize, dst.len());
    let mut got = 0;
    let mut runs = crate::inplace::shown_runs(start, len);
    if runs.is_empty() {
        runs.push((start, len));
    }
    for (at, n) in runs {
        let piece = &mut dst[at - start..at - start + n];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        // (What failed may have written its first pages.)
        piece.fill(0);
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            piece.fill(0);
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    }
    got
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let create = |buffer: &mut Option<ID3D12Resource>| {
            // SAFETY: plain creation of a read-back buffer.
            unsafe {
                self.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    buffer,
                )
            }
        };
        let mut made = create(&mut buffer);
        if made.is_err() && crate::fetchmem::on() {
            // A small buffer must not cost the title its life: one more try after a moment, while the card
            // retires what it holds; the caller goes on without a read back.
            std::thread::sleep(std::time::Duration::from_millis(5));
            buffer = None;
            made = create(&mut buffer);
        }
        match made {
            Ok(()) => {
                if let Some(b) = &buffer {
                    set_residency_priority(&self.device, b, D3D12_RESIDENCY_PRIORITY_LOW);
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let direct = upload_resident();
        let flags = if direct {
            D3D12_HEAP_FLAG_NONE
        } else {
            not_resident()
        };
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    flags,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if !direct {
                        resident(&self.device, b)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "an upload buffer".into());
        }
        match made {
            Ok(()) => {
                let b = buffer?;
                set_residency_priority(&self.device, &b, D3D12_RESIDENCY_PRIORITY_LOW);
                Some((b, data.cast()))
            }
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

/// Applies tiered WDDM residency priority via `ID3D12Device1::SetResidencyPriority`
/// when live `@residency_priority=1` (startup default `VICTORY_RESIDENCY_PRIORITY`,
/// default OFF). Zero-cost no-op when OFF or on devices without `ID3D12Device1`.
/// CREDITS: TrustNo1/Darner commit 1712fee / larpcity/larp commit 6308c71 (GPL-3).
pub(crate) fn set_residency_priority(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    priority: D3D12_RESIDENCY_PRIORITY,
) {
    if !crate::live_off!(
        crate::switch::LiveFlag::ResidencyPriority,
        "VICTORY_RESIDENCY_PRIORITY"
    ) {
        return;
    }
    if let (Ok(dev1), Ok(pageable)) = (
        device.cast::<ID3D12Device1>(),
        resource.cast::<ID3D12Pageable>(),
    ) {
        let objects = [Some(pageable)];
        let priorities = [priority];
        // SAFETY: live device1 and pageable resource; count is 1.
        let _ = unsafe { dev1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) };
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

/// Whether the direct swap chain uses `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` +
/// `DXGI_PRESENT_ALLOW_TEARING` (ported from `larp-gpu/src/host.rs`): presents
/// at interval 0 reach the screen without waiting for the fixed refresh grid,
/// enabling FreeSync/VRR and avoiding 60 Hz judder (`VICTORY_PRESENT_TEARING=0`
/// disables). Set once when the direct swap chain is created.
static TEARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn present_tearing_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_PRESENT_TEARING")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

fn swap_chain_flags() -> DXGI_SWAP_CHAIN_FLAG {
    if TEARING.load(Ordering::Relaxed) {
        DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
    } else {
        DXGI_SWAP_CHAIN_FLAG(0)
    }
}

pub(crate) fn present_flags() -> DXGI_PRESENT {
    if TEARING.load(Ordering::Relaxed) {
        DXGI_PRESENT_ALLOW_TEARING
    } else {
        DXGI_PRESENT(0)
    }
}

enum PresentOutput {
    Direct(IDXGISwapChain3),
    IgpuFg(crate::igpu_fg::IgpuBridge),
    SameFg(crate::igpu_fg::SameCardBridge),
    /// Transient placeholder while dropping `Direct` to release `hwnd` before attaching FG.
    Detached,
}

pub(crate) struct Presenter {
    output: PresentOutput,
    /// Non-blocking background Intel iGPU device + shader compilation (`VICTORY_IGPU_FG=2|3`).
    pending_igpu: Option<crate::igpu_fg::PendingIgpuInit>,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    /// Presents published, which the sender makes in order
    /// ([`present_off_line`]).
    published: u64,
    hwnd: HWND,
    meter: Meter,
    /// Composes a second presented plane over the first ([`crate::compose`]).
    composer: Option<crate::compose::Composer>,
    /// Fallback single-plane UI overlay painter (`@ui_plane_fallback`).
    overlay_blit: Option<crate::compose::OverlayBlit>,
    panel: panel::Panel,
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// Makes the frame meter's lines of every 5 s: on a thread of ours
/// ("victory-meter"), so presenting goes on (`VICTORY_METER_THREAD`, on
/// unless `=0`: by the presenting thread, as before). Their counters are
/// taken a moment later than the frames they are divided by; they are only
/// logged. Never waits: the thread takes them in order.
fn meter_lines(lines: impl FnOnce() + Send + 'static) {
    // Read here: whether the meter's lines of every 5 s leave the presenting thread.
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("VICTORY_METER_THREAD").as_deref() != Ok("0"));
    #[cfg(feature = "diagnostics")]
    let on = crate::ab::pick("VICTORY_METER_THREAD").unwrap_or(on);
    type Lines = Box<dyn FnOnce() + Send>;
    static TO: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Lines>>>> = OnceLock::new();
    let to = on.then(|| {
        TO.get_or_init(|| {
            let (to, from) = std::sync::mpsc::channel::<Lines>();
            std::thread::Builder::new()
                .name("victory-meter".into())
                .spawn(move || {
                    for lines in from {
                        lines();
                    }
                })
                .ok()
                .map(|_| Mutex::new(to))
        })
        .as_ref()
    });
    match to.flatten() {
        Some(to) => {
            let lines: Lines = Box::new(lines);
            if let Err(back) = to.lock().unwrap_or_else(|e| e.into_inner()).send(lines) {
                (back.0)();
            }
        }
        None => lines(),
    }
}

struct Meter {
    last_present: windows::core::HRESULT,
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// For the slow-frame line: the last present, frames presented, the usual
    /// frame (ms, moving average), the counters at the last present and the
    /// line epoch then.
    last_frame: std::time::Instant,
    frame_no: u64,
    usual_ms: f64,
    snap: [u64; 8],
    snap_epoch: u64,
    /// For the window title's state: the last present and the longest time
    /// between two presents since the last title.
    prev_present: std::time::Instant,
    worst_gap_ms: f64,
    /// Inter-present intervals (µs) accumulated for the 5 s frame-pacing line
    /// (ported from `larp-gpu/src/host.rs` `Meter::intervals_line`).
    presented: Option<std::time::Instant>,
    intervals: Vec<u32>,
    /// The caption the window had, once read.
    #[allow(dead_code)]
    caption: Option<Vec<u16>>,
}

/// What the game is doing, for the window title: shaders still being built
/// (draws without one are left out meanwhile), a stutter in the last second
/// (a frame of 2.5 times the average and 200 ms or more), many textures
/// coming in, or nothing of these.
fn title_state(making: u64, worst_ms: f64, avg_ms: f64, texture_mb: f64) -> String {
    if making > 0 {
        format!("building shaders ({making} left)")
    } else if worst_ms >= 200.0 && worst_ms >= avg_ms * 2.5 {
        format!("stutter ({worst_ms:.0} ms frame)")
    } else if texture_mb >= 48.0 {
        "loading textures".to_owned()
    } else {
        "running".to_owned()
    }
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            last_present: windows::Win32::Foundation::S_OK,
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            last_frame: now,
            frame_no: 0,
            usual_ms: 0.0,
            snap: [0; 8],
            snap_epoch: 0,
            prev_present: now,
            worst_gap_ms: 0.0,
            presented: None,
            intervals: Vec::new(),
            caption: None,
        }
    }

    /// The slow-frame line (`VICTORY_SLOW_FRAME_MS`): where the time between
    /// two presents went. Ours: preparing submissions (of it title memory
    /// copies and texture refreshes), waiting for the card, copying back;
    /// the rest is outside our submissions (the title's own work and waits,
    /// or a thread of ours it waited for).
    fn slow_frame(&mut self) {
        let limit = slow_frame_ms();
        if limit <= 0.0 {
            return;
        }
        let now = std::time::Instant::now();
        let gap = now.duration_since(self.last_frame).as_secs_f64() * 1000.0;
        self.last_frame = now;
        self.frame_no += 1;
        let epoch = LINE_EPOCH.load(Ordering::Relaxed);
        let cur = [
            SUBMISSION_US[0].load(Ordering::Relaxed),
            SUBMISSION_US[1].load(Ordering::Relaxed),
            PREPARING[0].load(Ordering::Relaxed),
            PREPARING[1].load(Ordering::Relaxed),
            PREPARING[2].load(Ordering::Relaxed),
            PREPARING[3].load(Ordering::Relaxed),
            COPY_BACK[0].load(Ordering::Relaxed),
            crate::draw::drawn(),
        ];
        let taken = epoch != self.snap_epoch;
        let d: [u64; 8] = std::array::from_fn(|i| {
            if taken && i < 7 {
                cur[i]
            } else {
                cur[i].saturating_sub(self.snap[i])
            }
        });
        (self.snap, self.snap_epoch) = (cur, epoch);
        let usual = self.usual_ms;
        // The usual frame follows slowly and takes a spike only in part.
        self.usual_ms = if usual == 0.0 {
            gap
        } else {
            usual * 0.9 + gap.min(usual * 2.0) * 0.1
        };
        if self.frame_no < 3 || gap < limit || gap < usual * 1.6 {
            return;
        }
        let ms = |us: u64| us as f64 / 1e3;
        let ours = ms(d[0]) + ms(d[1]) + ms(d[6]);
        tracing::info!(
            "slow frame {}: {gap:.0} ms between presents (usual {usual:.0}); ours: preparing {:.1} ms (copies {:.1} ms {:.1} MB, \
             textures {:.1} ms {:.1} MB), waiting for the card {:.1} ms, copying back {:.1} ms; outside our submissions \
             {:.0} ms; {} draws, {} pipelines waiting (VICTORY_SLOW_FRAME_MS)",
            self.frame_no,
            ms(d[0]),
            ms(d[2]),
            d[3] as f64 / 1e6,
            ms(d[4]),
            d[5] as f64 / 1e6,
            ms(d[1]),
            ms(d[6]),
            (gap - ours).max(0.0),
            d[7],
            crate::pipeline::making()
        );
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Record a frame once the swap chain has accepted it.
    fn record_present(&mut self, hwnd: HWND, status: windows::core::HRESULT) -> bool {
        use windows::Win32::Foundation::S_OK;
        if status != S_OK && status != self.last_present {
            tracing::warn!(?status, "swap chain did not present the frame");
        }
        self.last_present = status;
        if status != S_OK {
            return false;
        }
        self.frame(hwnd);
        true
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.slow_frame();
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
            emu_hist_on_present();
        }
        {
            let now = std::time::Instant::now();
            let gap = now.duration_since(self.prev_present).as_secs_f64() * 1000.0;
            self.prev_present = now;
            self.worst_gap_ms = self.worst_gap_ms.max(gap);
            if let Some(before) = self.presented.replace(now) {
                self.intervals
                    .push((now - before).as_micros().min(u128::from(u32::MAX)) as u32);
            }
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        #[cfg(feature = "diagnostics")]
        emu_hist_note_draws(draws);
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // What the game is doing, for the window title (read before the
        // lines' thread takes the counters).
        let state = title_state(
            // Only what draws wait on, not the background guesses.
            crate::pipeline::wanted(),
            std::mem::take(&mut self.worst_gap_ms),
            ms,
            PREPARING[3].load(Ordering::Relaxed) as f64 / 1e6 / frames,
        );
        // The lines (every second, and more every 5 s: sorting, system
        // calls, some forty lines written) are made by a thread of ours
        // ([`meter_lines`]), not by the presenting thread, the lane: about
        // 3 ms each second there (run ask-1), and 30 ms each 5 s (lane2-0).
        // Their counters are taken there, a moment after the frames counted.
        let five = self.logged.elapsed() >= std::time::Duration::from_secs(5);
        let mut intervals = if five {
            self.logged = std::time::Instant::now();
            std::mem::take(&mut self.intervals)
        } else {
            Vec::new()
        };
        #[cfg(feature = "diagnostics")]
        let copy_stats_frames = if five {
            std::mem::take(&mut self.copy_stats_frames) as f64
        } else {
            0.0
        };
        meter_lines(move || {
            // Of a frame, ms preparing submissions and ms waiting for the GPU.
            let [cpu, gpu] = [0, 1]
                .map(|i| SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
                let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
                PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
            });
            let [back_ms, back_mb] = [0, 1]
                .map(|i| COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames);
            LINE_EPOCH.fetch_add(1, Ordering::Relaxed);
            let dropped = crate::draw::take_dropped() as f64 / frames;
            let skipped_list = crate::draw::take_skipped_by_list() as f64 / frames;
            let skipped_builder = crate::draw::take_skipped_builder() as f64 / frames;
            let indirect = crate::list::take_indirect() as f64 / frames;
            let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
            let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
            let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
            let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
            let packed_ovf = BUDGET_NOTES[2].swap(0, Ordering::Relaxed) as f64 / frames;
            tracing::info!(
                "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22); packed_overflow {packed_ovf:.2}/frame"
            );
            crate::shadow::exact_line(frames);
            crate::descriptor::sync_line(frames);
            late_line(frames);
            crate::queue::behind_line(frames);
            card_clock_line(frames, ms);
            upq::line(frames);
            rec::line(frames);
            #[cfg(feature = "diagnostics")]
            spans::line(frames);
            crate::shadow::back_line(frames);
            crate::prep_parts::line(frames);
            crate::thread_cpu::line(frames);
            crate::draw::task18_line(frames);
            #[cfg(feature = "diagnostics")]
            split_line(frames);
            {
                let [passes, pieces, compares] =
                    [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if passes + compares > 0.0 {
                    tracing::info!(
                        "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                         ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes",
                        if rehash_runs() { "on" } else { "off" }
                    );
                }
            }
            {
                let [own, asking, still, all] = [0, 1, 2, 3].map(|i| {
                    crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64
                        / 1000.0
                        / frames
                });
                if all >= 1.0 {
                    tracing::info!(
                        "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                         is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                         hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                    );
                }
                let [through, left, filled, short] = [0, 1, 2, 3].map(|i| {
                    crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames
                });
                if through + left + filled > 0.0 {
                    tracing::info!(
                        "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                         {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                         {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                         with less than was mapped (looked at again)"
                    );
                }
            }
            {
                let [copies, joined] =
                    [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if copies > 0.0 {
                    tracing::info!(
                        "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                         (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                        if join_copies() { "on" } else { "off" }
                    );
                }
            }
            // Passes over the heap's buffer views for shaders that pick them by index.
            let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
            let picked_ms =
                crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
            // Copies between depth textures and their colour twins, each way.
            let [twin_to_depth, twin_to_colour] = [2, 3]
                .map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
            // Depth planes drawn from their twins.
            let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
            // Copies in the card's memory (`crate::shadow::cards`).
            let card = crate::shadow::card_stats();
            #[cfg(feature = "diagnostics")]
            let slow = crate::watch::slow_asks();
            // Over the same frames as the counts above.
            #[cfg(feature = "diagnostics")]
            let drops = crate::pipeline::take_drops();
            if !five {
                return;
            }
            if intervals.len() >= 2 {
                let over_100ms = intervals.iter().filter(|&&us| us > 100_000).count();
                let mut steps: Vec<u32> =
                    intervals.windows(2).map(|w| w[0].abs_diff(w[1])).collect();
                intervals.sort_unstable();
                steps.sort_unstable();
                let at = |sorted: &[u32], share: f64| {
                    f64::from(sorted[((sorted.len() - 1) as f64 * share).round() as usize]) / 1e3
                };
                tracing::info!(
                    "times between presents over {} frames: shortest {:.1} ms, median {:.1}, 95th percentile {:.1}, 99th {:.1}, longest {:.1} (over 100 ms: {}); change from one to the next: median {:.1} ms, 95th percentile {:.1}, largest {:.1}",
                    intervals.len(),
                    at(&intervals, 0.0),
                    at(&intervals, 0.5),
                    at(&intervals, 0.95),
                    at(&intervals, 0.99),
                    at(&intervals, 1.0),
                    over_100ms,
                    at(&steps, 0.5),
                    at(&steps, 0.95),
                    at(&steps, 1.0),
                );
            }
            let five_frames = intervals.len().max(1) as f64;
            let [
                tg,
                tt,
                tu,
                gu,
                r_global,
                r_nohost,
                r_twinalias,
                r_layout,
                r_buf_off,
                r_buf_noshadow,
                bg,
                bu,
                b_ro,
                b_war,
            ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
                .map(|i| crate::list::TEX_BARRIER_STATS[i].swap(0, Ordering::Relaxed));
            if tg > 0 || gu > 0 {
                tracing::info!(
                    "enhanced barriers per frame (TEX_TARGETED={}, BUF_TARGETED={}): \
                         {:.0} targeted ({:.0} trans, {:.0} tex-uav, {:.0} buf-grp [{:.0} buf-uav, {:.0} ro-skip, {:.0} war]), \
                         {:.0} global-uav [fallback: buf_off={:.0} global={:.0} buf_no_shadow={:.0} no_host={:.0} twin_alias={:.0} layout_cap={:.0}]",
                    u8::from(crate::list::tex_barrier_targeted_on()),
                    crate::list::buf_barrier_targeted_mode(),
                    tg as f64 / five_frames,
                    tt as f64 / five_frames,
                    tu as f64 / five_frames,
                    bg as f64 / five_frames,
                    bu as f64 / five_frames,
                    b_ro as f64 / five_frames,
                    b_war as f64 / five_frames,
                    gu as f64 / five_frames,
                    r_buf_off as f64 / five_frames,
                    r_global as f64 / five_frames,
                    r_buf_noshadow as f64 / five_frames,
                    r_nohost as f64 / five_frames,
                    r_twinalias as f64 / five_frames,
                    r_layout as f64 / five_frames,
                );
            }
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            {
                let [queued, due, away, partly, oldest] = [0, 1, 2, 3, 4]
                    .map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                         {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                         the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                         as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                         {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                         {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                         {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
            }
            tracing::info!(
                "slots of textures made while lists sent before them ran, shown once those had run (VICTORY_SHOW_NEW_LATER={}), since the start: {}",
                u8::from(crate::descriptor::host::show_new_later()),
                crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
            );
            tracing::info!(
                "textures shown, since the start (crate::texlate): {}",
                crate::texlate::line()
            );
            if let Some(line) = crate::texstore::line() {
                tracing::info!("{line}");
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] =
                    [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] =
                    [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                         levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                         {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                         out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                         {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] =
                    [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] = [0, 1, 2, 3]
                    .map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 {
                        "opened, taken again"
                    } else {
                        "left as they were"
                    },
                    if mode & 4 != 0 {
                        "told as well"
                    } else {
                        "counted only"
                    },
                    if mode & 2 != 0 {
                        "made due again"
                    } else {
                        "left as they were"
                    }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                         {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                         ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            vram_census();
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                     {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                     GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                     dropped {dropped:.0} without a host pipeline ({making} being made), \
                     skipped {skipped_list:.0} by skip list ({skipped_builder:.0} builder off), and \
                     {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                     textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                     {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            {
                static TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static FRAMES_60S: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                FRAMES_60S.fetch_add(frames.round().max(1.0) as u64, Ordering::Relaxed);
                if TICKS.fetch_add(1, Ordering::Relaxed) % 60 == 59 {
                    let f60 = FRAMES_60S.swap(0, Ordering::Relaxed).max(1) as f64;
                    let real_drops = crate::pipeline::take_real_drops();
                    if !real_drops.is_empty() {
                        let top: Vec<String> = real_drops
                            .iter()
                            .take(12)
                            .map(|(why, n)| format!("{n} ({:.1}/f) {why}", *n as f64 / f60))
                            .collect();
                        tracing::info!(
                            "real dropped / never-built draws (last 60s, top {} of {}): [{}]",
                            top.len(),
                            real_drops.len(),
                            top.join("; ")
                        );
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3]
                    .map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                traffic::line(copy_stats_frames);
                crate::copystat::log(copy_stats_frames);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        });
        let base_title = std::env::var("VICTORY_WINDOW_TITLE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "SimLauncher".to_owned());
        let mult = crate::igpu_fg::shown_multiplier();
        let text = if mult >= 2 {
            let shown_fps = crate::igpu_fg::display_fps().unwrap_or(fps * f64::from(mult));
            let tag = if crate::igpu_fg::active_device() == crate::igpu_fg::FgDevice::Same {
                "same-card"
            } else {
                "iGPU"
            };
            format!(
                "{base_title} | {state} | {shown_fps:.0} fps ({tag} {mult}x, base {fps:.1}) {ms:.1} ms/frame"
            )
        } else {
            format!("{base_title} | {state} | {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame")
        };
        let mut text: Vec<u16> = text.encode_utf16().collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

#[cfg(test)]
mod present_status_tests {
    use super::{HWND, Meter};
    use windows::Win32::Foundation::{DXGI_STATUS_OCCLUDED, E_FAIL, S_OK};

    #[test]
    fn the_meter_counts_successful_presents_across_a_failure() {
        let mut meter = Meter::new();
        let hwnd = HWND::default();
        assert!(meter.record_present(hwnd, S_OK));
        assert!(!meter.record_present(hwnd, DXGI_STATUS_OCCLUDED));
        assert!(!meter.record_present(hwnd, E_FAIL));
        assert!(!meter.record_present(hwnd, E_FAIL));
        assert!(meter.record_present(hwnd, S_OK));
        assert_eq!(meter.frames, 2);
        assert_eq!(meter.last_present, S_OK);
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    #[allow(dead_code)]
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_planes(texture, state, None, frame)
    }

    /// Shows `texture`, optionally alpha-compositing a second `overlay` plane
    /// over it (Series S two-plane presentation), and returns them to their states.
    pub(crate) fn present_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
    ) -> Option<bool> {
        self.present_planes_inner(texture, state, overlay, frame, true)
    }

    fn present_planes_inner(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
        allow_primary: bool,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let fallback_on = crate::compose::ui_plane_fallback_on();
        let over_desc = overlay.map(|(over, _)| unsafe { over.GetDesc() });
        let planes = if allow_primary {
            overlay.and_then(|(over, over_state)| {
                let od = over_desc.as_ref()?;
                Some((
                    over,
                    D3D12_RESOURCE_STATES(over_state as i32),
                    crate::compose::view(&desc)?,
                    crate::compose::view(od)?,
                ))
            })
        } else {
            None
        };
        if allow_primary && overlay.is_some() && planes.is_none() {
            static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = WARNED.fetch_add(1, Ordering::Relaxed);
            if n < 8 || n % 600 == 0 {
                let od = over_desc.as_ref().unwrap();
                tracing::warn!(
                    frame,
                    base_format = desc.Format.0,
                    base_flags = desc.Flags.0,
                    base_size = ?(desc.Width, desc.Height),
                    over_format = od.Format.0,
                    over_flags = od.Flags.0,
                    over_size = ?(od.Width, od.Height),
                    fallback = fallback_on,
                    "two-plane compose view rejected; {}",
                    if fallback_on { "using direct UI overlay fallback" } else { "dropping overlay plane" }
                );
            }
        }
        let format = if planes.is_some() {
            DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            let Some(format) = swap_format(desc.Format) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            format
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let state_u32 = state;
        let p = presenter.as_mut()?;
        // The swap chain is this thread's from here: the presents published
        // were made, and the back buffer moved past them.
        wait_presented(p.published);
        if let Some(pending) = p.pending_igpu.as_ref()
            && let Some(ready) = pending.try_take()
        {
            p.pending_igpu = None;
            match ready {
                Ok(prepared) => {
                    // Drain in-flight primary-GPU presents and clear cached copy lists so
                    // `Direct`'s swap chain releases `hwnd` cleanly before iGPU attaches.
                    settle_now(WHY_SYNC);
                    p.ahead.clear();
                    p.copy.reset();
                    p.copy.close();
                    p.output = PresentOutput::Detached;
                    let attach = match prepared {
                        crate::igpu_fg::PreparedFg::Igpu(p_igpu) => {
                            crate::igpu_fg::IgpuBridge::from_prepared(
                                self, p.hwnd, width, height, format, p_igpu,
                            )
                            .map(PresentOutput::IgpuFg)
                        }
                        crate::igpu_fg::PreparedFg::Same(p_same) => {
                            crate::igpu_fg::SameCardBridge::from_prepared(
                                self, p.hwnd, width, height, format, p_same,
                            )
                            .map(PresentOutput::SameFg)
                        }
                    };
                    match attach {
                        Ok(out) => {
                            p.output = out;
                            if p.format != format {
                                p.composer = None;
                                p.overlay_blit = None;
                            }
                            (p.width, p.height, p.format) = (width, height, format);
                        }
                        Err(error) => {
                            tracing::warn!(%error, "Frame Generation attach failed; keeping primary GPU");
                            match self.create_direct_swap_chain(p.hwnd, width, height, format) {
                                Ok(sc) => {
                                    p.output = PresentOutput::Direct(sc);
                                    (p.width, p.height, p.format) = (width, height, format);
                                }
                                Err(sc_err) => {
                                    tracing::warn!(%sc_err, "could not restore primary swap chain");
                                    return None;
                                }
                            }
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "dual-GPU iGPU Frame Generation unavailable; presenting on primary GPU");
                }
            }
        }
        if matches!(p.output, PresentOutput::Detached) {
            return None;
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    if fallback_on {
                        tracing::warn!(error = %e, "two-plane composer not made; falling back to direct UI overlay draw");
                        drop(presenter);
                        return self
                            .present_planes_inner(texture, state_u32, overlay, frame, false);
                    }
                    tracing::warn!(error = %e, "two-plane composer not made; showing base plane only");
                    drop(presenter);
                    return self.present_planes_inner(texture, state_u32, None, frame, false);
                }
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            let resized = match &mut p.output {
                PresentOutput::Direct(sc) => unsafe {
                    sc.ResizeBuffers(BUFFERS, width, height, format, swap_chain_flags())
                        .map_err(|e| format!("{e}"))
                },
                PresentOutput::IgpuFg(fg) => fg
                    .resize(self, width, height, format)
                    .map_err(|e| format!("{e}")),
                PresentOutput::SameFg(fg) => fg
                    .resize(self, width, height, format)
                    .map_err(|e| format!("{e}")),
                PresentOutput::Detached => Err("swap chain detached".to_owned()),
            };
            match resized {
                Ok(()) => {
                    if p.format != format {
                        p.composer = None;
                        p.overlay_blit = None;
                    }
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    if fallback_on {
                        tracing::warn!(error = %e, "two-plane composer not made after resize; falling back to direct UI overlay draw");
                        drop(presenter);
                        return self
                            .present_planes_inner(texture, state_u32, overlay, frame, false);
                    }
                    tracing::warn!(error = %e, "two-plane composer not made after resize; showing base plane only");
                    drop(presenter);
                    return self.present_planes_inner(texture, state_u32, None, frame, false);
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state_u32 as i32);
        // SAFETY: our swap chain, list and live source texture(s).
        unsafe {
            let back = match &p.output {
                PresentOutput::Direct(sc) => {
                    let index = sc.GetCurrentBackBufferIndex();
                    let Ok(b) = sc.GetBuffer::<ID3D12Resource>(index) else {
                        return None;
                    };
                    b
                }
                PresentOutput::IgpuFg(fg) => fg.target.clone(),
                PresentOutput::SameFg(fg) => fg.target.clone(),
                PresentOutput::Detached => return None,
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead
                    .iter()
                    .position(|(_, flown)| *flown <= finished)
                    .or_else(|| {
                        let list = self.new_list().ok()?;
                        list.close();
                        p.ahead.push((list, 0));
                        Some(p.ahead.len() - 1)
                    })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.keep(texture);
            let list = &copy.list;
            let composed = if let Some((over, over_state, base_fmt, over_fmt)) = planes {
                copy.keep(over);
                if let Some(composer) = p.composer.as_mut() {
                    let mut pre = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(
                            texture,
                            state,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        ));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(
                            over,
                            over_state,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        ));
                    }
                    pre.push(transition(
                        &back,
                        D3D12_RESOURCE_STATE_PRESENT,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    ));
                    list.ResourceBarrier(&pre);
                    let compose_slot = slot.map_or(0, |i| i + 1);
                    if let Err(err) = composer.record(
                        self,
                        compose_slot,
                        list,
                        [(texture, base_fmt), (over, over_fmt)],
                        &back,
                        (width, height),
                    ) {
                        copy.close();
                        drop(back);
                        drop(presenter);
                        if fallback_on {
                            tracing::warn!(%err, "could not record display composite; falling back to direct UI overlay draw");
                            return self
                                .present_planes_inner(texture, state_u32, overlay, frame, false);
                        }
                        tracing::warn!(%err, "could not record display composite; presenting the base plane");
                        return self.present_planes_inner(texture, state_u32, None, frame, false);
                    }
                    static ONCE: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            frame,
                            width,
                            height,
                            base_format = base_fmt.0,
                            overlay_format = over_fmt.0,
                            "display output: compositing two planes (overlay active)"
                        );
                    }
                    let mut post = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(
                            texture,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            state,
                        ));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(
                            over,
                            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            over_state,
                        ));
                    }
                    post.push(transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                    list.ResourceBarrier(&post);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !composed {
                let mut pre = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                pre.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                list.ResourceBarrier(&pre);
                list.CopyResource(&back, texture);
                if fallback_on
                    && let Some((over, over_state_u32)) = overlay
                    && let Some(od) = over_desc.as_ref()
                {
                    if let Some((srv_fmt, needs_copy)) = crate::compose::view_fallback(od) {
                        if p.overlay_blit.is_none() {
                            match crate::compose::OverlayBlit::new(self, format) {
                                Ok(b) => p.overlay_blit = Some(b),
                                Err(err) => {
                                    static ERR_WARN: std::sync::atomic::AtomicU64 =
                                        std::sync::atomic::AtomicU64::new(0);
                                    let n = ERR_WARN.fetch_add(1, Ordering::Relaxed);
                                    if n < 4 || n % 600 == 0 {
                                        tracing::warn!(%err, format = format.0, "UI overlay fallback painter not made");
                                    }
                                }
                            }
                        }
                        if let Some(blit) = p.overlay_blit.as_mut() {
                            copy.keep(over);
                            list.ResourceBarrier(&[transition(
                                &back,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_RENDER_TARGET,
                            )]);
                            let compose_slot = slot.map_or(0, |i| i + 1);
                            match blit.record(
                                self,
                                compose_slot,
                                list,
                                over,
                                od,
                                D3D12_RESOURCE_STATES(over_state_u32 as i32),
                                srv_fmt,
                                needs_copy,
                                &back,
                                (width, height),
                            ) {
                                Ok(scratch) => {
                                    if let Some(ref s) = scratch {
                                        copy.keep(s);
                                    }
                                    static FB_ONCE: std::sync::atomic::AtomicBool =
                                        std::sync::atomic::AtomicBool::new(false);
                                    if !FB_ONCE.swap(true, Ordering::Relaxed) {
                                        tracing::warn!(
                                            frame,
                                            width,
                                            height,
                                            over_format = od.Format.0,
                                            needs_copy,
                                            "UI plane fallback active: drawing overlay directly onto scene"
                                        );
                                    }
                                }
                                Err(err) => {
                                    static REC_WARN: std::sync::atomic::AtomicU64 =
                                        std::sync::atomic::AtomicU64::new(0);
                                    let n = REC_WARN.fetch_add(1, Ordering::Relaxed);
                                    if n < 4 || n % 600 == 0 {
                                        tracing::warn!(%err, "UI overlay fallback record failed");
                                    }
                                }
                            }
                            list.ResourceBarrier(&[transition(
                                &back,
                                D3D12_RESOURCE_STATE_RENDER_TARGET,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            )]);
                        }
                    } else {
                        static UNSUP_WARN: std::sync::atomic::AtomicU64 =
                            std::sync::atomic::AtomicU64::new(0);
                        let n = UNSUP_WARN.fetch_add(1, Ordering::Relaxed);
                        if n < 4 || n % 600 == 0 {
                            tracing::warn!(
                                frame,
                                over_format = od.Format.0,
                                over_flags = od.Flags.0,
                                over_dim = od.Dimension.0,
                                over_samples = od.SampleDesc.Count,
                                "UI overlay fallback cannot sample overlay plane"
                            );
                        }
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if composed {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let res = crate::capture::read_back(&self.device, list, &back);
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        res
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() || composed {
                None
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            #[cfg(feature = "diagnostics")]
            let watched = if composed {
                None
            } else {
                crate::popwatch::take(&self.device, list, texture)
            };
            p.panel.draw(self, copy, &back, (width, height), format);
            let hud_rect = p.panel.rect().unwrap_or([0; 4]);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            let igpu_slot = match &mut p.output {
                PresentOutput::Direct(_) => {
                    if composed {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_PRESENT,
                        )]);
                    } else {
                        let mut post = Vec::with_capacity(2);
                        if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                            post.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                        }
                        post.push(transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_PRESENT,
                        ));
                        list.ResourceBarrier(&post);
                    }
                    None
                }
                PresentOutput::IgpuFg(fg) => {
                    if !composed && state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                        list.ResourceBarrier(&[transition(
                            texture,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            state,
                        )]);
                    }
                    let slot = fg.record_readback(list);
                    if slot.is_none() {
                        fg.finish_without_readback(list);
                    }
                    slot
                }
                PresentOutput::SameFg(fg) => {
                    if !composed && state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                        list.ResourceBarrier(&[transition(
                            texture,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            state,
                        )]);
                    }
                    let slot = fg.record_handoff(list);
                    if slot.is_none() {
                        fg.finish_without_handoff(list);
                    }
                    slot
                }
                PresentOutput::Detached => None,
            };
            copy.close();
            // Published, the sender also presents behind it (for Direct swap chain).
            let handed = slot.is_some()
                && present_off_line()
                && matches!(&p.output, PresentOutput::Direct(_));
            let flown = match slot {
                Some(i) => {
                    let flown = if handed {
                        let sc = match &p.output {
                            PresentOutput::Direct(sc) => sc,
                            _ => unreachable!(),
                        };
                        self.own_flight(copy, true, Some(sc))
                    } else {
                        self.execute_own(copy)
                    };
                    p.published += u64::from(handed);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            match &mut p.output {
                PresentOutput::IgpuFg(fg) => {
                    if let Some(sidx) = igpu_slot {
                        fg.notify_submitted(self, sidx, hud_rect);
                    }
                }
                PresentOutput::SameFg(fg) => {
                    if let Some(sidx) = igpu_slot {
                        fg.notify_submitted(self, sidx, hud_rect);
                    }
                }
                PresentOutput::Direct(_) | PresentOutput::Detached => {}
            }
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            let mut showing = crate::timeline::span("the host's Present");
            let pp_pr = crate::prep_parts::start();
            let status = match &p.output {
                PresentOutput::Direct(sc) if !handed => sc.Present(0, present_flags()),
                PresentOutput::Direct(_) => windows::Win32::Foundation::S_OK,
                PresentOutput::IgpuFg(fg) => {
                    fg.pace_frame();
                    windows::Win32::Foundation::S_OK
                }
                PresentOutput::SameFg(fg) => {
                    fg.pace_frame();
                    windows::Win32::Foundation::S_OK
                }
                PresentOutput::Detached => windows::Win32::Foundation::S_OK,
            };
            crate::prep_parts::stop(crate::prep_parts::Part::WaitPresent, pp_pr);
            crate::prep_parts::flush_local();
            showing.next("the frame meter");
            if status == windows::Win32::Foundation::S_OK {
                p.panel.frame(p.meter.line_due());
            }
            let presented = p.meter.record_present(p.hwnd, status);
            showing.end();
            if !presented {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    fn create_direct_swap_chain(
        &self,
        hwnd: HWND,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<IDXGISwapChain3> {
        // SAFETY: plain DXGI swap-chain creation for our window on the primary queue.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let tearing_ok = if present_tearing_wanted() {
                let mut tearing = windows::core::BOOL(0);
                let asked = factory.cast::<IDXGIFactory5>().and_then(|f| {
                    f.CheckFeatureSupport(
                        DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                        std::ptr::from_mut(&mut tearing).cast(),
                        std::mem::size_of::<windows::core::BOOL>() as u32,
                    )
                });
                asked.is_ok() && tearing.as_bool()
            } else {
                false
            };
            TEARING.store(tearing_ok, Ordering::Relaxed);
            static TEARING_LOG: std::sync::Once = std::sync::Once::new();
            TEARING_LOG.call_once(|| {
                tracing::info!(
                    tearing = tearing_ok,
                    wanted = present_tearing_wanted(),
                    "swap chain: present tearing mode (VICTORY_PRESENT_TEARING=0 disables)"
                );
            });
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: swap_chain_flags().0 as u32,
                ..Default::default()
            };
            factory
                .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // Always start presenting immediately on the primary GPU so the title thread
        // never stalls waiting for Intel iGPU device creation or HLSL compilation.
        let swap_chain = self.create_direct_swap_chain(hwnd, width, height, format)?;
        let pending_igpu = crate::igpu_fg::PendingIgpuInit::spawn(self, format);
        let copy = self.new_list()?;
        copy.close();
        tracing::info!(width, height, format = format.0, "presenting to a window");
        self.log_video_memory("right after the swap chain is made");
        Ok(Presenter {
            output: PresentOutput::Direct(swap_chain),
            pending_igpu,
            width,
            height,
            format,
            copy,
            ahead: Vec::new(),
            published: 0,
            hwnd,
            meter: Meter::new(),
            composer: None,
            overlay_blit: None,
            panel: panel::Panel::new(),
        })
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] =
            [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        // (`VICTORY_VRAM_BUDGET_MB`: no more than that is taken as the budget)
        let budget = vram_budget_cap().map_or(own.Budget, |cap| own.Budget.min(cap));
        Some([budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [
                m.Budget,
                m.CurrentUsage,
                m.AvailableForReservation,
                m.CurrentReservation,
            ]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer to fetch `total` bytes into: the usual size (16 MiB steps)
    /// while the PC has room, smaller ones when host memory pressure
    /// is on or the system turns it down, and one more try of the
    /// least after a moment (the card retires what it holds meanwhile).
    /// `None` only when not even the least fits: the caller skips the fetch
    /// (`crate::fetchmem::skipped`). The buffer, its mapping and its size.
    pub(crate) fn fetch_buffer(&self, total: u64) -> Option<(ID3D12Resource, usize, u64)> {
        crate::fetchmem::buffer(
            total,
            crate::residency::pressured(),
            |size| self.shared_buffer(size),
            || std::thread::sleep(std::time::Duration::from_millis(5)),
        )
        .map(|((buffer, data), size)| (buffer, data as usize, size))
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_inner(size, true)
    }

    /// As [`Host::shared_buffer`], created resident directly without a
    /// separate `MakeResident()` / `mapped()` round-trip, for short-lived list
    /// staging copies (`VICTORY_UPLOAD_RESIDENT=1`).
    pub(crate) fn shared_buffer_local(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_inner(size, false)
    }

    fn shared_buffer_inner(
        &self,
        size: u64,
        explicit_resident: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let flags = if explicit_resident {
            not_resident()
        } else {
            D3D12_HEAP_FLAG_NONE
        };
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    flags,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if explicit_resident {
                        resident(&self.device, b)?;
                        mapped(&self.device)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a shared buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    pub(crate) fn mapped_card_buffer(
        &self,
        size: u64,
        written: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident(&self.device, b)?;
                    mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                not_resident(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        if made.is_ok()
            && let Some(b) = &buffer
        {
            set_residency_priority(&self.device, b, D3D12_RESIDENCY_PRIORITY_HIGH);
        }
        let made = made
            .and_then(|()| {
                buffer
                    .as_ref()
                    .map_or(Ok(()), |b| resident(&self.device, b))
            })
            .and_then(|()| mapped(&self.device));
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
pub(crate) fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!(
                    "; list {i} of {}, of its {}: {n}",
                    runs.len(),
                    notes.len()
                ));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
pub(crate) fn indirects_around(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    done: usize,
    all: &indirects::Shared,
) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct {
            indirects::before(history, at, mesh)
        } else {
            indirects::before(history, at, indirect)
        };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

/// The stop line for a list with `done` breadcrumbs completed. Microsoft
/// documents `pLastBreadcrumbValue` as the *number* of completed ops: the
/// last one that finished is at `done - 1`, and `history[done]` is the
/// first that had not completed. The old "stopped at command {done} of
/// {count}" read as one-based numbering and was taken to name the last
/// completed command, so say both explicitly, with zero-based indices.
/// `None` when the runtime reports no such command in `history`.
pub(crate) fn stopped_command(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    done: u32,
    count: u32,
) -> Option<String> {
    if done >= count || done as usize >= history.len() {
        return None;
    }
    let op = history[done as usize].0;
    Some(if done == 0 {
        format!(
            "; no command completed of {count}; the first uncompleted is command index 0 (op {op})"
        )
    } else {
        let last = done - 1;
        let last_op = history[last as usize].0;
        format!(
            "; {done} of {count} commands completed, last at index {last} (op {last_op}); the first uncompleted is command index {done} (op {op})"
        )
    })
}

#[cfg(test)]
mod breadcrumbs {
    use super::stopped_command;
    use windows::Win32::Graphics::Direct3D12::D3D12_AUTO_BREADCRUMB_OP;

    /// The op named is the first one that had *not* completed, at a
    /// zero-based index. This holds when none ran and when the last
    /// breadcrumb is the one that stopped the list.
    #[test]
    fn the_named_op_is_the_first_command_that_had_not_completed() {
        let op = D3D12_AUTO_BREADCRUMB_OP;
        let history = [op(46), op(3), op(15), op(6)];

        assert_eq!(
            stopped_command(&history, 0, 4).as_deref(),
            Some("; no command completed of 4; the first uncompleted is command index 0 (op 46)")
        );
        assert_eq!(
            stopped_command(&history, 1, 4).as_deref(),
            Some(
                "; 1 of 4 commands completed, last at index 0 (op 46); the first uncompleted is command index 1 (op 3)"
            )
        );
        assert_eq!(
            stopped_command(&history, 3, 4).as_deref(),
            Some(
                "; 3 of 4 commands completed, last at index 2 (op 15); the first uncompleted is command index 3 (op 6)"
            )
        );

        // A finished list has no stop command; nor does a driver that
        // reports more breadcrumbs than it handed us, or u32::MAX.
        assert_eq!(stopped_command(&history, 4, 4), None);
        assert_eq!(stopped_command(&history, 4, 8), None);
        assert_eq!(stopped_command(&history, u32::MAX, 4), None);
    }
}

pub(crate) fn in_flight(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    markers: &[(u32, String)],
    done: usize,
) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done]
        .iter()
        .rposition(barrier)
        .map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("SimLauncher"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(
            !text.contains("thing 4 done"),
            "the oldest entries are dropped"
        );
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::Batch;
    use crate::shadow::Shadow;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
        VirtualAlloc,
    };

    const PAGE: usize = 64 << 10;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Title memory for the tests (never given back: copies of it stay in
    /// the guards): write-watched, or a view of a section.
    fn title(len: usize, view: bool) -> usize {
        // SAFETY: plain allocations.
        let at = unsafe {
            if view {
                let section = CreateFileMappingW(
                    -1isize as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    len as u32,
                    std::ptr::null(),
                );
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                // As the runtime tells of it.
                crate::title_memory_section(section as usize, len as u64, true);
                crate::title_memory_remapped(at, len);
                crate::title_memory_view(at, len, section as usize, 0);
                at
            } else {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                ) as usize
            }
        };
        assert_ne!(at, 0);
        at
    }

    /// Title memory of `blocks` pages in a placeholder, one view to a page,
    /// and every fourth page not there: as a title that streams has it.
    fn with_holes(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a placeholder and a section of our own.
        unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(at, 0);
            let len = blocks * PAGE;
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                (len >> 32) as u32,
                len as u32,
                std::ptr::null(),
            );
            for block in (0..blocks).filter(|b| b % 4 != 3) {
                let to = at + block * PAGE;
                VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    (block * PAGE) as u64,
                    PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, to);
                crate::title_memory_remapped(to, PAGE);
            }
            at
        }
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast()
        }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    // Held by what asks as a submission does: one at a time, as submissions
    // are.
    use crate::watch::SUBMITTING as ONE;

    /// Prepares as a submission does: one asking for all the ranges, the
    /// refreshes in several flushes, the asking's end.
    fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let asked: Vec<(usize, usize)> = ranges
            .iter()
            .filter(|r| !r.0.unwatched())
            .map(|r| (r.1, r.1 + r.2))
            .collect();
        crate::watch::ask_once(&asked);
        let mut batch = Batch {
            // (As `Batch::refresh_front` sets it.)
            fresh: crate::watch::stamps_on().then(crate::watch::standing),
            ..Batch::default()
        };
        for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
            for (shadow, at, len) in part {
                batch.add(shadow, *at, *len);
            }
            batch.flush();
        }
        crate::watch::ask_once_end();
    }

    /// Whatever is written where, by the title or by us, and whichever
    /// copies (of both kinds of memory, over one another, none on a page
    /// line) are refreshed in which ranges: a refreshed range holds what
    /// title memory holds.
    #[test]
    fn refreshed_ranges_hold_title_memory() {
        refreshed_ranges(0x1234_5678_9ABC_DEF1);
    }

    /// The same, with the refreshes that copies' stamps say are fresh left
    /// out (`VICTORY_REFRESH_STAMPS`).
    #[test]
    fn refreshed_ranges_hold_title_memory_with_stamps() {
        crate::watch::STAMPS_FORCED.store(true, std::sync::atomic::Ordering::Relaxed);
        refreshed_ranges(0x0F1E_2D3C_4B5A_6978);
    }

    fn refreshed_ranges(seed: u64) {
        // SAFETY (all blocks): title memory and copies of the test's own,
        // written by this thread and, in `Batch::flush`, by the threads that
        // refresh, which are done when it returns.
        let mut random = Random(seed);
        const LEN: usize = 24 * PAGE;
        let regions = [title(LEN, false), title(LEN, true)];
        let mut copies = Vec::new();
        for &region in &regions {
            for (from, to) in [
                (0, LEN),
                (100, LEN - 5000),
                (3 * PAGE + 777, 9 * PAGE + 10),
                (8 * PAGE, 8 * PAGE + 300),
                (PAGE, 20 * PAGE),
            ] {
                let data = memory(to - from);
                copies.push((
                    Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false),
                    data,
                ));
            }
        }
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for round in 0..600 {
            for _ in 0..random.below(4) {
                let at = regions[random.below(2)] + random.below(LEN - 64);
                let n = 1 + random.below(60);
                if random.below(3) == 0 {
                    // What shaders wrote.
                    let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                    let now: Vec<u8> = was
                        .iter()
                        .map(|b| {
                            if random.below(2) == 0 {
                                *b
                            } else {
                                random.below(256) as u8
                            }
                        })
                        .collect();
                    Shadow::put(at, &was, &now);
                    assert!(
                        now.iter().enumerate().all(|(i, &b)| byte(at + i) == b),
                        "not put"
                    );
                    continue;
                }
                for i in 0..n {
                    unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                }
            }
            let mut ranges = Vec::new();
            for (shadow, _) in &copies {
                if random.below(3) == 0 {
                    continue;
                }
                let (start, len) = shadow.span();
                let (start, len) = (start as usize, len as usize);
                // Often the range of the time before, as a list's is.
                let from = if random.below(2) == 0 {
                    0
                } else {
                    random.below(len)
                };
                let n = if random.below(2) == 0 {
                    len - from
                } else {
                    1 + random.below(len - from)
                };
                ranges.push((shadow.clone(), start + from, n));
            }
            if ranges.is_empty() {
                continue;
            }
            let flushes = 1 + random.below(3);
            submission(&ranges, flushes);
            for (shadow, at, n) in &ranges {
                let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
                let start = shadow.span().0 as usize;
                let same = unsafe {
                    std::slice::from_raw_parts(*at as *const u8, *n)
                        == std::slice::from_raw_parts(data.add(at - start), *n)
                };
                assert!(
                    same,
                    "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}",
                    byte(*at)
                );
            }
        }
    }

    /// A copy in the card's memory, with the card's side and the sends to it
    /// played by the test.
    struct Carded {
        shadow: Arc<Shadow>,
        data: usize,
        start: usize,
        len: usize,
        /// The last send, the last send every fetch to come is behind, and
        /// the card's bytes: the queue's order is the order it is locked in.
        card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
        /// Whether a flight that writes it has not landed.
        flying: std::sync::atomic::AtomicBool,
        /// The dword of each eight its shaders write.
        class: usize,
    }

    impl Carded {
        fn new(start: usize, len: usize, class: usize) -> Carded {
            let data = memory(len);
            Carded {
                shadow: Shadow::unbacked(start as u64, data, len as u64, true),
                data: data as usize,
                start,
                len,
                card: std::sync::Mutex::new((0, 0, vec![0; len])),
                flying: std::sync::atomic::AtomicBool::new(false),
                class,
            }
        }

        /// What changed on the CPU's side goes up.
        fn send(&self) {
            let mut card = self.card.lock().unwrap();
            card.0 += 1;
            let (number, merged) = (card.0, card.1);
            for (a, b) in self.shadow.send_up(number, merged) {
                // SAFETY: the copy's bytes; nothing writes those that are to
                // go up.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (self.data + a) as *const u8,
                        card.2[a..b].as_mut_ptr(),
                        b - a,
                    )
                };
            }
        }
    }

    /// Everything at once: the title writes its memory on two threads, the
    /// submitting thread puts its bytes in under shader writes
    /// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
    /// the card's memory, one not), sends up what changed and declares what
    /// the next flight's shaders write, and what flights wrote is landed
    /// meanwhile (`crate::land`, beside the guards). When all of it stands
    /// still and the copies are refreshed once more, each of them, and the
    /// card's side of those that have one, hold what title memory holds, and
    /// title memory what was written last.
    ///
    /// Into the first copy shaders write besides through a view nobody
    /// declared, words the title does not write: nothing that goes up ever
    /// puts an older value over those.
    ///
    /// (It fails in the first rounds if `landed_beside` notes nothing, or
    /// only takes the block out of the guards' clean ones and leaves its bit,
    /// or if a fault leaves the bit; in some thousand rounds,
    /// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
    #[test]
    fn landings_title_writes_and_light_refreshes_at_once() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(crate::safecopy::on());
        const LEN: usize = 24 * PAGE;
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120);
        let region = title(LEN, true);
        let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
        let carded = [
            Carded::new(region, LEN, 3),
            Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5),
        ];
        let plain = {
            let (start, len) = (region + 700, LEN - 9000);
            let data = memory(len);
            (
                Shadow::unbacked(start as u64, data, len as u64, false),
                start,
                len,
                data as usize,
            )
        };
        // What was last written so, by offset.
        let mut undeclared = std::collections::HashMap::new();
        let exact = std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
        let stop = AtomicBool::new(false);
        // Also when an assertion fails on one of the threads.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        // Held shared by who writes title memory, alone while it is looked at.
        let still = std::sync::RwLock::new(());
        let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
        std::thread::scope(|s| {
            for t in 0..2usize {
                let (stop, still) = (&stop, &still);
                s.spawn(move || {
                    let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                    let mut value = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        {
                            let _moving = still.read().unwrap();
                            for _ in 0..3 {
                                value += 1;
                                // Of each eight dwords, one a thread.
                                let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                                dword(at).store(value, Ordering::Relaxed);
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_micros(20));
                    }
                });
            }
            // Lands flights.
            {
                let (carded, stop) = (&carded, &stop);
                s.spawn(move || {
                    let _stop = Stop(stop);
                    while let Ok((which, ranges, value)) = flights.recv() {
                        let c = &carded[which];
                        // Fetched: the card's bytes, behind every send so far.
                        let (after, now) = {
                            let card = c.card.lock().unwrap();
                            (card.0, card.2.clone())
                        };
                        // By piece: 64 KiB of title memory.
                        let mut pieces = Vec::new();
                        for &(from, to) in &ranges {
                            let mut at = from;
                            while at < to {
                                let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                                pieces.push((at, next, now.as_ptr() as usize + at));
                                at = next;
                            }
                        }
                        let parts: Vec<_> = pieces.chunks(3).collect();
                        crate::land::each(parts.len(), &|i| {
                            let mut notes = crate::land::Notes::default();
                            // SAFETY: the bytes of `now`; each piece once.
                            unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                            notes.flush();
                        });
                        for &(from, to) in &ranges {
                            for at in
                                (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class)
                            {
                                // (The next fetch may have brought more.)
                                assert!(
                                    dword(c.start - region + at).load(Ordering::Relaxed) >= value,
                                    "not landed"
                                );
                            }
                        }
                        let done: Vec<_> = ranges
                            .iter()
                            .map(|&(a, b)| (c.start + a, c.start + b))
                            .collect();
                        c.shadow.copy_back_done(&done);
                        c.card.lock().unwrap().1 = after;
                        c.flying.store(false, Ordering::Release);
                    }
                });
            }
            let _stop = Stop(&stop);
            let mut random = Random(0xABCD_EF01_2345_6789);
            let check = |round: usize, random: &mut Random, quiet: bool| {
                for c in &carded {
                    if c.shadow.writes_pending() {
                        let mut runs = usize::MAX;
                        assert!(
                            !c.shadow.merge_under_writes(c.start, c.len, &mut runs),
                            "round {round}"
                        );
                    }
                }
                let mut ranges = Vec::new();
                for (shadow, start, len) in carded
                    .iter()
                    .map(|c| (&c.shadow, c.start, c.len))
                    .chain([(&plain.0, plain.1, plain.2)])
                {
                    // All of it, or a part; often the same part.
                    let (from, n) = match random.below(3) {
                        _ if quiet => (0, len),
                        0 => (0, len),
                        1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                        _ => {
                            let from = random.below(len / 4) * 4;
                            (
                                from,
                                (4 + random.below((len - from) / 4) * 4).min(len - from),
                            )
                        }
                    };
                    ranges.push((shadow.clone(), start + from, n));
                }
                submission(&ranges, 1 + random.below(3));
                carded.iter().for_each(Carded::send);
            };
            let mut value = 1u32;
            for round in 0..rounds {
                check(round, &mut random, false);
                if exact {
                    let c = &carded[0];
                    let mut card = c.card.lock().unwrap();
                    for _ in 0..40 {
                        value += 1;
                        let at = random.below(LEN / 32) * 32 + 4 * 6;
                        card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        undeclared.insert(at, value);
                    }
                }
                // The flight of this submission: its shaders' writes.
                for (which, c) in carded.iter().enumerate() {
                    if c.flying.swap(true, Ordering::Acquire) {
                        continue;
                    }
                    value += 1;
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    let first = random.below(6) * PAGE / 2;
                    for k in 0..2 {
                        let from = first + k * 9 * PAGE + 4 * random.below(9000);
                        let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                        if from < to {
                            ranges.push((from, to));
                        }
                    }
                    for &(from, to) in &ranges {
                        c.shadow.writing(c.start + from, to - from);
                    }
                    {
                        let mut card = c.card.lock().unwrap();
                        for &(from, to) in &ranges {
                            for at in
                                (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class)
                            {
                                card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                    fly.send((which, ranges, value)).unwrap();
                }
                if round % 20 != 19 {
                    continue;
                }
                // Still: no flight in the air, no title write.
                let _still = still.write().unwrap();
                while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                    assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                    std::thread::yield_now();
                }
                check(round, &mut random, true);
                // SAFETY: the test's own memory, written by nobody now.
                let bytes = |at: usize, len: usize| unsafe {
                    std::slice::from_raw_parts(at as *const u8, len)
                };
                let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
                for c in &carded {
                    let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                    assert_eq!(
                        first(held, there),
                        None,
                        "round {round}: a card copy's CPU side (class {})",
                        c.class
                    );
                    let card = c.card.lock().unwrap();
                    let mut side = card.2.clone();
                    if c.class == carded[0].class {
                        // (They may have been landed meanwhile, by a flight
                        // that declared their range, and may not.)
                        for (&at, &value) in &undeclared {
                            let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                            assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                            side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                        }
                    }
                    assert_eq!(
                        first(&side, there),
                        None,
                        "round {round}: a card copy's card side (class {})",
                        c.class
                    );
                }
                assert_eq!(
                    first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)),
                    None,
                    "round {round}: the other copy"
                );
            }
            drop(fly);
        });
    }

    /// The title's bytes put in under shader writes, for a copy of 174 MB
    /// whose shader writes were declared as 40 ranges that overlap, with 12
    /// pages written since. Run with `--ignored --nocapture`, and with
    /// `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn bytes_under_overlapping_ranges() {
        const BIG: usize = 174 << 20;
        let big = title(BIG, true);
        // SAFETY (both): the test's own memory.
        unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
        let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        copy.update(big, BIG);
        copy.take_dirty();
        for i in 0..40 {
            copy.writing(big + i * 5920, BIG - i * 5920);
        }
        let mut best = f64::MAX;
        for round in 0..30 {
            for i in 0..12 {
                unsafe {
                    ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8)
                        .write_volatile(round as u8)
                };
            }
            let started = std::time::Instant::now();
            let mut runs = usize::MAX;
            assert!(!copy.merge_under_writes(big, BIG, &mut runs));
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
            copy.take_dirty();
        }
        println!(
            "VICTORY_LIGHT_REFRESH {}: best {best:.3} ms",
            crate::watch::light()
        );
    }

    /// Stamps (`VICTORY_REFRESH_STAMPS`): once a look found nothing new in a
    /// copy, its refreshes are left out with nothing asked; what the title
    /// writes, what is landed, a title copy of ours, each ends that until
    /// the copy took it; and a refresh left out keeps what shaders wrote.
    #[test]
    fn refreshes_left_out_by_stamps_hold_title_memory() {
        crate::watch::STAMPS_FORCED.store(true, std::sync::atomic::Ordering::Relaxed);
        for view in [false, true] {
            const LEN: usize = 4 * PAGE;
            let region = title(LEN, view);
            // SAFETY (all blocks): the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, LEN) };
            let data = memory(LEN);
            let copy = Shadow::unbacked(region as u64, data, LEN as u64, false);
            let whole = [(copy.clone(), region, LEN)];
            let same = |from: usize, to: usize| unsafe {
                std::slice::from_raw_parts((region + from) as *const u8, to - from)
                    == std::slice::from_raw_parts(data.add(from), to - from)
            };
            // Whether a refresh of it would be left out now, by a submission's
            // asking (again if a test beside ended it).
            let fresh = || {
                (0..100).any(|_| {
                    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
                    crate::watch::ask_once(&[(region, region + LEN)]);
                    let fresh = copy.fresh(region, LEN, &crate::watch::standing());
                    crate::watch::ask_once_end();
                    fresh
                })
            };
            let settle = || {
                for _ in 0..3 {
                    submission(&whole, 1);
                }
                assert!(same(0, LEN), "view {view}");
                assert!(fresh(), "view {view}: never stamped");
            };
            settle();
            // The title writes.
            unsafe { ((region + 2 * PAGE + 5) as *mut u8).write_volatile(9) };
            assert!(!fresh(), "view {view}: the title wrote");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after the title wrote");
            settle();
            // What shaders wrote is landed.
            let was: Vec<u8> = (0..16)
                .map(|i| unsafe { ((region + PAGE + 64 + i) as *const u8).read() })
                .collect();
            Shadow::put(region + PAGE + 64, &was, &[7; 16]);
            assert!(!fresh(), "view {view}: landed");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after the landing");
            settle();
            // A title copy of ours while the submission's asking stands: the
            // note takes the stamp. (Again if a test beside ended the asking
            // before it. View memory is not asked about: the asking stands
            // by write-watched memory beside it.)
            let mut told = false;
            let watched = title(PAGE, false);
            for round in 0..100 {
                if round > 0 {
                    settle();
                }
                let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
                crate::watch::ask_once(&[(region, region + LEN), (watched, watched + PAGE)]);
                unsafe {
                    std::ptr::write_bytes((region + 3 * PAGE + 10) as *mut u8, 5 + round as u8, 4)
                };
                crate::watch::wrote(region + 3 * PAGE + 10, 4);
                told = !copy.stamped(0, LEN);
                crate::watch::ask_once_end();
                if told {
                    break;
                }
            }
            assert!(told, "view {view}: our copy was not told");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after our copy");
            settle();
            // Shaders write a range of the copy: left out, the refresh keeps
            // their bytes, and the title's as they are beside them.
            copy.writing(region + PAGE, 64);
            unsafe { std::ptr::write_bytes(data.add(PAGE), 3, 64) };
            assert!(fresh(), "view {view}: nothing new for shader writes");
            submission(&whole, 1);
            assert!(
                unsafe { std::slice::from_raw_parts(data.add(PAGE), 64) }
                    .iter()
                    .all(|&b| b == 3)
            );
            assert!(
                same(0, PAGE) && same(PAGE + 64, LEN),
                "view {view}: beside shader writes"
            );
        }
    }

    /// A range nothing wrote is known to be as it was, at its ends too, and
    /// is so no more once something wrote it.
    #[test]
    fn unchanged_ranges_are_known() {
        for view in [false, true] {
            let region = title(8 * PAGE, view);
            // (A page read for the first time counts as written.)
            // SAFETY: the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
            let data = memory(8 * PAGE);
            let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
            // Ends in the middle of pages.
            let (at, len) = (region + 500, 5 * PAGE);
            let look = |expected: bool, what: &str| {
                // The submission's one asking, which takes two ranges. (Again
                // if a submission of another test ended it.)
                let mut known = false;
                for _ in 0..100 {
                    crate::watch::ask_once(&[
                        (at, at + len),
                        (region + 7 * PAGE, region + 8 * PAGE),
                    ]);
                    known = copy.nothing_new(at, len);
                    if known || !expected {
                        break;
                    }
                }
                assert_eq!(known, expected, "view {view}: {what}");
                let copied = copy.update(at, len);
                crate::watch::ask_once_end();
                copied
            };
            assert_eq!(look(false, "never taken"), len);
            assert_eq!(look(true, "taken"), 0);
            assert_eq!(look(true, "taken"), 0);
            // SAFETY: the test's own memory.
            unsafe { ((region + 600) as *mut u8).write_volatile(1) };
            // (The kernel names the 4 KiB, the guards only the block.)
            assert_eq!(
                look(false, "written at its end"),
                if view { PAGE } else { 4096 } - 500
            );
            assert_eq!(look(true, "taken again"), 0);
            // Outside the range, on its last page.
            // SAFETY: as above.
            unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
            assert_eq!(look(false, "written on its last page"), 500);
            // A longer range was never taken whole.
            assert!(!copy.nothing_new(region, 6 * PAGE));
        }
    }

    /// Of a copy in the card's memory only the dwords title memory changed go
    /// up, and none beside them, not even between two in 64 bytes; a page
    /// never taken goes up whole.
    #[test]
    fn only_what_differs_goes_up() {
        let region = title(4 * PAGE, true);
        let data = memory(4 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
        copy.update(region, 4 * PAGE);
        assert_eq!(
            copy.take_dirty(),
            [(0, 4 * PAGE)],
            "all of it, though zeros are no change"
        );
        // What the relay does: shader writes into title memory, and into the
        // CPU's side.
        crate::watch::landing(region + PAGE + 640, 64);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
            std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
        }
        copy.update(region, 4 * PAGE);
        let again = copy.take_dirty();
        // SAFETY: as above.
        unsafe {
            ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
            ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
            ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
            // The value that was there.
            ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
        }
        copy.update(region, 4 * PAGE);
        let written = copy.take_dirty();
        if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
            assert_eq!(again, []);
            assert_eq!(
                written,
                [
                    (2 * PAGE + 128, 2 * PAGE + 132),
                    (2 * PAGE + 136, 2 * PAGE + 144)
                ]
            );
        } else {
            assert_eq!(again, [(PAGE, 2 * PAGE)]);
            assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
        }
        // SAFETY: as above.
        assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
    }

    /// The refreshes of a frame as run record-1 had them: 30 submissions, the
    /// first with a copy for each of 4,400 ranges, the others with 60 and a
    /// big copy that 55 landed pieces and 9 title writes opened, while a
    /// thread lands what shaders wrote. Run with `--ignored --nocapture`,
    /// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn frame_of_refreshes() {
        let mut random = Random(0x9876_5432_1234_5671);
        const EACH: usize = 224 << 10;
        const BIG: usize = 174 << 20;
        let watched = title(3000 * EACH, false);
        // `VICTORY_BENCH_HOLES=0`: views without holes.
        let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
        let views = if holes {
            with_holes(1400 * EACH / PAGE)
        } else {
            title(1400 * EACH, true)
        };
        let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
        let big = title(BIG, true);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
            for at in (views..views + 1400 * EACH)
                .step_by(PAGE)
                .filter(|&at| there(at))
            {
                std::ptr::write_bytes(at as *mut u8, 1, PAGE);
            }
            std::ptr::write_bytes(big as *mut u8, 1, BIG);
        }
        let mut small = Vec::new();
        for i in 0..4400 {
            let (start, at) = if i < 3000 {
                (watched, i * EACH)
            } else {
                (views, (i - 3000) * EACH)
            };
            let data = memory(EACH);
            // The range views read, not all of the copy.
            small.push((
                Shadow::unbacked((start + at) as u64, data, EACH as u64, false),
                start + at + 4000,
                EACH - 9000,
            ));
        }
        let heap = (
            Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true),
            big,
            BIG,
        );
        // The same memory, as another copy: what is landed is landed through
        // it, and the refreshes are of the first.
        let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
        let (mut sum, mut landing) = (0.0, 0.0);
        const FRAMES: usize = 12;
        for frame in 0..FRAMES {
            let mut took = [0f64; 2];
            for i in 0..30 {
                // The title's writes, and the relay's beside the submission.
                for _ in 0..9 {
                    let at = views + random.below(1400 * EACH / 8) * 8;
                    if there(at) {
                        // SAFETY: the test's own memory.
                        unsafe { (at as *mut u64).write_volatile(frame as u64) };
                    }
                }
                for _ in 0..60 {
                    let at = watched + random.below(3000 * EACH / 8) * 8;
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
                let first = random.below(BIG / PAGE - 60);
                let lands = lands.clone();
                let land = std::thread::spawn(move || {
                    let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                    let started = std::time::Instant::now();
                    for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                        let pieces: Vec<_> = pieces
                            .iter()
                            .map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize))
                            .collect();
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; nothing else lands here.
                        unsafe { lands.land_card(&pieces, 0, &mut notes) };
                        notes.flush();
                    }
                    started.elapsed().as_secs_f64() * 1e3
                });
                let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                    small.iter().cloned().chain([heap.clone()]).collect()
                } else {
                    (0..60)
                        .map(|_| small[random.below(4400)].clone())
                        .chain([heap.clone()])
                        .collect()
                };
                let started = std::time::Instant::now();
                submission(&ranges, 3);
                took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
                let put = land.join().unwrap();
                if frame >= 2 {
                    landing += put;
                }
                heap.0.take_dirty();
            }
            if frame >= 2 {
                sum += took[0] + took[1];
                for k in 0..2 {
                    best[k] = best[k].min(took[k]);
                    asking[k] += took[k];
                }
            }
        }
        println!(
            "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
             others {:.2} (best {:.2}); the landing thread's puts {:.2}",
            crate::watch::light(),
            sum / (FRAMES - 2) as f64,
            asking[0] / (FRAMES - 2) as f64,
            best[0],
            asking[1] / (FRAMES - 2) as f64,
            best[1],
            landing / (FRAMES - 2) as f64,
        );
        #[cfg(feature = "diagnostics")]
        println!(
            "per frame, as `crate::watch::asks`: {:?}",
            crate::watch::asks().map(|n| n / FRAMES as u64)
        );
    }
}

#[cfg(test)]
mod batch {
    // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::{Batch, RamBand, ram_band};
    use std::sync::Arc;

    #[test]
    fn ram_band_tracks_resident_and_commit_pressure() {
        const M: u64 = 1 << 20;
        // The measured local Series S baseline stayed calm (32 GB machine,
        // roughly 11 GB commit limit).
        assert_eq!(
            ram_band(
                RamBand::Calm,
                3857 * M,
                7500 * M,
                15900 * M,
                3962 * M,
                32 * 1024 * M,
                11 * 1024 * M
            ),
            RamBand::Calm
        );
        // Private commit alone crosses the watch watermark.
        assert_eq!(
            ram_band(
                RamBand::Calm,
                3857 * M,
                8200 * M,
                15900 * M,
                3962 * M,
                32 * 1024 * M,
                11 * 1024 * M
            ),
            RamBand::Watch
        );
        // The measured Series X commit failure was High.
        assert_eq!(
            ram_band(
                RamBand::Calm,
                4452 * M,
                10191 * M,
                16047 * M,
                154 * M,
                32 * 1024 * M,
                11 * 1024 * M
            ),
            RamBand::High
        );
    }

    #[test]
    fn ram_band_exits_only_below_lower_watermarks() {
        const M: u64 = 1 << 20;
        assert_eq!(
            ram_band(
                RamBand::High,
                4452 * M,
                8900 * M,
                16047 * M,
                1200 * M,
                32 * 1024 * M,
                11 * 1024 * M
            ),
            RamBand::Watch,
            "just under the entry mark does not drop straight to calm"
        );
        assert_eq!(
            ram_band(
                RamBand::Watch,
                3857 * M,
                6600 * M,
                15900 * M,
                3962 * M,
                32 * 1024 * M,
                11 * 1024 * M
            ),
            RamBand::Calm,
            "all lower watermarks met"
        );
    }

    #[test]
    fn ram_band_does_not_toggle_below_the_entry_watermark() {
        const M: u64 = 1 << 20;
        let mut band = RamBand::Calm;
        for private in [7500 * M, 8200 * M, 8200 * M, 8200 * M] {
            band = ram_band(
                band,
                3857 * M,
                private,
                15900 * M,
                3962 * M,
                32 * 1024 * M,
                11 * 1024 * M,
            );
        }
        assert_eq!(band, RamBand::Watch);
        band = ram_band(
            band,
            3857 * M,
            7800 * M,
            15900 * M,
            3962 * M,
            32 * 1024 * M,
            11 * 1024 * M,
        );
        assert_eq!(band, RamBand::Watch);
    }

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
        let keeps = |memory| super::vram_idle_for(memory, true);
        let gib = 1024 * 1024 * 1024;
        assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
        assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
        assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(keeps(None), 5_000);
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn textures_are_kept_while_the_card_has_room() {
        use super::vram_keep;
        let gib = 1 << 30;
        assert_eq!(vram_keep(100 * gib, 84 * gib).0, 600_000);
        // Past it: the longest idle ones, enough to come down.
        assert_eq!(vram_keep(100 * gib, 88 * gib), (5_000, 8 * gib));
        assert_eq!(vram_keep(100 * gib, 95 * gib), (3_000, 11 * gib));
        assert_eq!(vram_keep(100 * gib, 120 * gib), (3_000, 36 * gib));
        assert_eq!(vram_keep(0, 7).0, 5_000);
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
        assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
        assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }
}

#[cfg(test)]
mod flight_pace_tests {
    use super::*;

    #[test]
    fn flight_pace_unset_matches_defaults() {
        assert_eq!(resolve_late_most(None, false), 256);
        assert_eq!(resolve_late_most(Some(128), false), 128);
        assert_eq!(resolve_late_most(Some(0), false), 1);
        for why in [WHY_SYNC, WHY_VALUE, WHY_MOST, WHY_FENCE] {
            assert!(!settle_now_releases_submit_lock(why, true, false));
            assert!(!settle_now_releases_submit_lock(why, false, false));
        }
    }

    #[test]
    fn flight_pace_on_raises_late_most_and_respects_override() {
        assert_eq!(resolve_late_most(None, true), FLIGHT_PACE_LISTS);
        assert_eq!(FLIGHT_PACE_LISTS, 512);
        assert_eq!(resolve_late_most(Some(384), true), 384);
        assert_eq!(resolve_late_most(Some(0), true), 1);
    }

    #[test]
    fn flight_pace_releases_submit_lock_only_for_fence_and_value_with_relay() {
        assert!(settle_now_releases_submit_lock(WHY_FENCE, true, true));
        assert!(settle_now_releases_submit_lock(WHY_VALUE, true, true));
        assert!(!settle_now_releases_submit_lock(WHY_SYNC, true, true));
        assert!(!settle_now_releases_submit_lock(WHY_MOST, true, true));
        assert!(!settle_now_releases_submit_lock(WHY_FENCE, false, true));
        assert!(!settle_now_releases_submit_lock(WHY_VALUE, false, true));
    }

    #[test]
    fn settle_snapshot_watermark_covers_queued_and_settling_items() {
        let idle = settle_snapshot_target(10, 0);
        assert_eq!(idle, 10);
        assert!(settle_target_reached(10, idle));

        let settling = settle_snapshot_target(10, 0);
        assert!(!settle_target_reached(8, settling));
        assert!(!settle_target_reached(9, settling));
        assert!(settle_target_reached(10, settling));

        let queued = settle_snapshot_target(10, 3);
        assert_eq!(queued, 13);
        assert!(!settle_target_reached(12, queued));
        assert!(settle_target_reached(13, queued));
        assert!(settle_target_reached(15, queued));
    }

    #[test]
    fn target_snapshot_settle_does_not_block_concurrent_submitter() {
        use std::sync::{Arc, Condvar, Mutex};

        struct MockLine {
            taken: u64,
            queued: usize,
            landed_items: u64,
            waiting: bool,
        }

        let submitted = Arc::new(Mutex::new(2u64));
        let line = Arc::new(Mutex::new(MockLine {
            taken: 0,
            queued: 2,
            landed_items: 0,
            waiting: false,
        }));
        let landed = Arc::new(Condvar::new());

        let sub_a = Arc::clone(&submitted);
        let line_a = Arc::clone(&line);
        let cv_a = Arc::clone(&landed);
        let waiter = std::thread::spawn(move || {
            let want = {
                let _s = sub_a.lock().unwrap();
                let l = line_a.lock().unwrap();
                settle_snapshot_target(l.taken, l.queued)
            };
            assert_eq!(want, 2);
            let mut l = line_a.lock().unwrap();
            l.waiting = true;
            cv_a.notify_all();
            while !settle_target_reached(l.landed_items, want) {
                l = cv_a.wait(l).unwrap();
            }
            l.landed_items
        });

        {
            let mut l = line.lock().unwrap();
            while !l.waiting {
                l = landed.wait(l).unwrap();
            }
        }

        {
            let mut s = submitted
                .try_lock()
                .expect("submit lock must not be held across relay wait");
            *s += 1;
            let mut l = line.lock().unwrap();
            l.queued += 1;
        }

        {
            let mut l = line.lock().unwrap();
            l.taken += 2;
            l.queued -= 2;
            l.landed_items = l.taken;
            landed.notify_all();
        }

        let seen_landed = waiter.join().expect("waiter thread panicked");
        assert_eq!(seen_landed, 2);
        assert_eq!(line.lock().unwrap().queued, 1);
    }
}
