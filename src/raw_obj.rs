//! Lists and strings whose storage is made by worker threads, without the GIL.
//!
//! `PyList_New` and `PyUnicode_New` need the GIL. A batch had to put its
//! results into one large array first, have the objects allocated one after
//! the other, and copy the results into them. But what is behind these objects
//! is `malloc` memory to CPython as well: its allocator hands every block that
//! it does not know to `free` and `realloc`. So a worker makes the storage as
//! soon as it knows the size, and fills it while the contents are still in
//! its cache. Only the small list headers are left for the GIL.
//!
//! Used if a probe finds the expected layouts and CPython runs with its
//! normal allocators, which is asked for every batch (`tracemalloc` and debug
//! hooks change them). It needs a `malloc` that is fast on many threads, so it
//! is on by default with glibc only; `TUETOKEN_RAW_OBJECTS=0` or `=1` decides
//! otherwise. The one visible trace: `sys.getallocatedblocks()` does not count
//! these blocks.
use pyo3::prelude::*;

#[cfg(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
mod imp {
    use pyo3::ffi::{self, PyObject};
    use pyo3::Python;
    use std::ffi::{c_char, CStr};
    use std::sync::OnceLock;

    /// Words of a `str` before its text (the longest header), and which of
    /// them are its length and its state.
    const WORDS: usize = 7;
    const LEN: usize = 2;
    const STATE: usize = 4;
    /// A character of each kind: ASCII, Latin-1, UCS2, UCS4
    const CHARS: [char; 4] = ['a', 'é', '中', '🙂'];
    const WIDTH: [usize; 4] = [1, 1, 2, 4];
    /// The state of a new `str` of each kind: not interned (2 bits), kind (3
    /// bits), compact, ASCII, not static. CPython leaves the other bits of
    /// the word as they are in the fresh memory.
    const STATES: [u64; 4] = [1 << 2 | 1 << 5 | 1 << 6, 1 << 2 | 1 << 5, 2 << 2 | 1 << 5, 4 << 2 | 1 << 5];
    const STATE_MASK: u64 = 0xFF;

    pub(crate) struct Made {
        head: [[u64; WORDS]; 4],
        /// offset of the text
        text: [usize; 4],
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Raw(&'static Made);

    unsafe fn word(o: *mut PyObject, i: usize) -> *mut u64 {
        (o as *mut u64).add(i)
    }

    /// Does CPython take back `malloc` memory right now?
    fn allocator_ok() -> bool {
        static NAME: OnceLock<usize> = OnceLock::new();
        let f = *NAME.get_or_init(|| crate::python_symbol(c"_PyMem_GetCurrentAllocatorName"));
        if f == 0 {
            return false;
        }
        // SAFETY: `const char *f(void)` in every version that `probe` lets in;
        // null or a static string
        unsafe {
            let f: unsafe extern "C" fn() -> *const c_char = std::mem::transmute(f);
            let name = f();
            !name.is_null() && matches!(CStr::from_ptr(name).to_bytes(), b"pymalloc" | b"malloc")
        }
    }

    pub(crate) fn current(_gil: Python<'_>) -> Option<Raw> {
        static MADE: OnceLock<Option<Made>> = OnceLock::new();
        if !allocator_ok() {
            return None;
        }
        // SAFETY: the GIL is held
        MADE.get_or_init(|| unsafe { probe() }).as_ref().map(Raw)
    }

    unsafe fn probe() -> Option<Made> {
        let wanted = std::env::var("TUETOKEN_RAW_OBJECTS").map_or(cfg!(all(target_os = "linux", target_env = "gnu")), |v| v != "0");
        if !wanted || !cfg!(target_endian = "little") || !matches!(crate::python_minor(), Some(12..=14)) {
            return None;
        }
        let mut made = Made { head: [[0; WORDS]; 4], text: [0; 4] };
        for kind in 0..4 {
            // two strings that differ in their length only
            let new = |n: usize| ffi::PyUnicode_New(n as ffi::Py_ssize_t, CHARS[kind] as u32);
            let (a, b) = (new(700), new(900));
            let mut ok = !a.is_null() && !b.is_null();
            if ok {
                let at = ffi::PyUnicode_DATA(a) as usize - a as usize;
                ok = at % 8 == 0 && at > 8 * STATE && at <= 8 * WORDS && ffi::PyUnicode_DATA(b) as usize - b as usize == at;
                for i in 0..if ok { at / 8 } else { 0 } {
                    let mask = if i == STATE { STATE_MASK } else { u64::MAX };
                    let (x, y) = (word(a, i).read_volatile() & mask, word(b, i).read_volatile() & mask);
                    ok &= match i {
                        LEN => (x, y) == (700, 900),
                        STATE => x == STATES[kind] && y == x,
                        _ => x == y,
                    };
                    made.head[kind][i] = x;
                }
                ok &= made.head[kind][1] == &raw mut ffi::PyUnicode_Type as u64;
                made.text[kind] = at;
            }
            ffi::Py_XDECREF(a);
            ffi::Py_XDECREF(b);
            if !ok {
                ffi::PyErr_Clear();
                return None;
            }
        }
        // objects of our own must be as good as the interpreter's
        let mut ok = true;
        for kind in 0..4 {
            let s: String = std::iter::repeat_n(CHARS[kind], 5).collect();
            let theirs = ffi::PyUnicode_FromStringAndSize(s.as_ptr() as *const c_char, s.len() as ffi::Py_ssize_t);
            let (ours, text) = made.text(kind, 5);
            for i in 0..5 {
                let c = (CHARS[kind] as u32).to_le_bytes();
                std::ptr::copy_nonoverlapping(c.as_ptr(), text.add(i * WIDTH[kind]), WIDTH[kind]);
            }
            ok &= !theirs.is_null() && ffi::PyObject_RichCompareBool(ours, theirs, ffi::Py_EQ) == 1 && ffi::PyObject_Hash(ours) == ffi::PyObject_Hash(theirs);
            ffi::Py_XDECREF(theirs);
            ffi::Py_DECREF(ours);
        }
        let empty = ffi::PyList_New(0);
        if !empty.is_null() {
            let l = empty as *mut ffi::PyListObject;
            ok &= (*l).ob_item.is_null() && (*l).allocated == 0;
            ffi::Py_DECREF(empty);
        }
        if ok {
            let items = made.items(2);
            for i in 0..2 {
                ffi::Py_INCREF(ffi::Py_None());
                items.add(i).write(ffi::Py_None());
            }
            let l = made.list(items, 2);
            ok = ffi::PyList_Append(l, ffi::Py_None()) == 0 && ffi::PyList_Size(l) == 3 && ffi::PyList_GetItem(l, 2) == ffi::Py_None();
            ffi::Py_DECREF(l);
        }
        ffi::PyErr_Clear();
        (ok && !empty.is_null()).then_some(made)
    }

    impl Made {
        unsafe fn items(&self, n: usize) -> *mut *mut PyObject {
            if n == 0 {
                return std::ptr::null_mut();
            }
            let p = ffi::PyMem_RawMalloc(n * std::mem::size_of::<*mut PyObject>());
            assert!(!p.is_null(), "list alloc");
            p as *mut *mut PyObject
        }

        unsafe fn list(&self, items: *mut *mut PyObject, n: usize) -> *mut PyObject {
            let o = ffi::PyList_New(0);
            assert!(!o.is_null(), "list alloc");
            if n != 0 {
                let l = o as *mut ffi::PyListObject;
                (*l).ob_item = items;
                (*l).allocated = n as ffi::Py_ssize_t;
                (*l).ob_base.ob_size = n as ffi::Py_ssize_t;
            }
            o
        }

        unsafe fn text(&self, kind: usize, chars: usize) -> (*mut PyObject, *mut u8) {
            let (at, width) = (self.text[kind], WIDTH[kind]);
            let p = ffi::PyMem_RawMalloc(at + (chars + 1) * width) as *mut u8;
            assert!(!p.is_null(), "str alloc");
            let o = p as *mut PyObject;
            for i in 0..at / 8 {
                word(o, i).write(self.head[kind][i]);
            }
            word(o, LEN).write(chars as u64);
            let text = p.add(at);
            std::ptr::write_bytes(text.add(chars * width), 0, width);
            (o, text)
        }
    }

    impl Raw {
        /// Storage for the `n` items of a list (null for none).
        pub(crate) unsafe fn items(self, n: usize) -> *mut *mut PyObject {
            self.0.items(n)
        }

        /// The list of the `n` items in `items`, which it takes over. This
        /// one needs the GIL.
        pub(crate) unsafe fn list(self, items: *mut *mut PyObject, n: usize) -> *mut PyObject {
            self.0.list(items, n)
        }

        /// A new `str` of `chars` characters of `kind` (0 ASCII, 1 Latin-1,
        /// 2 UCS2, 3 UCS4), and the place of its text, which the caller has to
        /// write before anybody sees the object.
        pub(crate) unsafe fn text(self, kind: usize, chars: usize) -> (*mut PyObject, *mut u8) {
            self.0.text(kind, chars)
        }
    }

    /// Give back storage that did not become a list.
    pub(crate) unsafe fn free_items(items: *mut *mut PyObject) {
        ffi::PyMem_RawFree(items as *mut _);
    }
}

#[cfg(not(all(Py_3_12, target_pointer_width = "64", not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
mod imp {
    use pyo3::ffi::PyObject;
    /// there is no such thing
    #[derive(Clone, Copy)]
    pub(crate) enum Raw {}
    pub(crate) fn current(_gil: pyo3::Python<'_>) -> Option<Raw> {
        None
    }
    impl Raw {
        pub(crate) unsafe fn items(self, _: usize) -> *mut *mut PyObject {
            match self {}
        }
        pub(crate) unsafe fn list(self, _: *mut *mut PyObject, _: usize) -> *mut PyObject {
            match self {}
        }
        pub(crate) unsafe fn text(self, _: usize, _: usize) -> (*mut PyObject, *mut u8) {
            match self {}
        }
    }
    pub(crate) unsafe fn free_items(_: *mut *mut PyObject) {}
}

pub(crate) use imp::{free_items, Raw};

/// Proof that raw objects work right now.
pub(crate) fn current(py: Python<'_>) -> Option<Raw> {
    imp::current(py)
}
