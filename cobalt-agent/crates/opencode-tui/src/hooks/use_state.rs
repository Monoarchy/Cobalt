use std::cell::RefCell;
use std::rc::Rc;

/// Use state.
#[derive(Debug)]
pub struct UseState<T> {
    value: Rc<RefCell<T>>,
    changed: Rc<RefCell<bool>>,
}

impl<T: Clone> UseState<T> {
    /// New.
    pub fn new(initial: T) -> Self {
        Self {
            value: Rc::new(RefCell::new(initial)),
            changed: Rc::new(RefCell::new(false)),
        }
    }

    #[must_use]
    /// Get.
    pub fn get(&self) -> T {
        self.value.borrow().clone()
    }

    /// Set.
    pub fn set(&self, value: T) {
        *self.value.borrow_mut() = value;
        *self.changed.borrow_mut() = true;
    }

    /// Update.
    pub fn update<F>(&self, f: F)
    where
        F: FnOnce(&mut T),
    {
        f(&mut self.value.borrow_mut());
        *self.changed.borrow_mut() = true;
    }

    #[must_use]
    /// Changed.
    pub fn changed(&self) -> bool {
        *self.changed.borrow()
    }

    /// Clear changed.
    pub fn clear_changed(&self) {
        *self.changed.borrow_mut() = false;
    }
}

impl<T: Clone> Clone for UseState<T> {
    fn clone(&self) -> Self {
        Self {
            value: Rc::clone(&self.value),
            changed: Rc::clone(&self.changed),
        }
    }
}
