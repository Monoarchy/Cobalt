use std::cell::RefCell;
use std::rc::Rc;

type CleanupFn = Box<dyn FnMut()>;

/// Use effect.
pub struct UseEffect {
    cleanup: Rc<RefCell<Option<CleanupFn>>>,
}

impl UseEffect {
    #[must_use]
    /// New.
    pub fn new() -> Self {
        Self {
            cleanup: Rc::new(RefCell::new(None)),
        }
    }

    /// Un.
    pub fn run<F>(&self, effect: F)
    where
        F: FnOnce() -> Option<Box<dyn FnMut()>>,
    {
        if let Some(mut cleanup) = self.cleanup.borrow_mut().take() {
            cleanup();
        }

        if let Some(new_cleanup) = effect() {
            *self.cleanup.borrow_mut() = Some(new_cleanup);
        }
    }
}

impl std::fmt::Debug for UseEffect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UseEffect")
            .field(
                "has_cleanup",
                &self.cleanup.try_borrow().is_ok_and(|c| c.is_some()),
            )
            .finish()
    }
}

impl Default for UseEffect {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for UseEffect {
    fn drop(&mut self) {
        if let Some(mut cleanup) = self.cleanup.borrow_mut().take() {
            cleanup();
        }
    }
}
