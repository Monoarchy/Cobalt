#[cfg(feature = "gui")]
mod imp {
    use anyhow::{anyhow, Result};
    use std::cell::RefCell;
    use tao::{
        dpi::LogicalSize,
        event::{Event, WindowEvent},
        event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy},
        platform::run_return::EventLoopExtRunReturn,
        window::{Icon, WindowBuilder},
    };
    use wry::{NewWindowResponse, WebViewBuilder};

    #[derive(Debug, Clone, Copy)]
    pub enum GuiCommand {
        Quit,
    }

    #[derive(Clone)]
    pub struct GuiCloseHandle {
        proxy: EventLoopProxy<GuiCommand>,
    }

    impl GuiCloseHandle {
        pub fn close(&self) {
            let _ = self.proxy.send_event(GuiCommand::Quit);
        }
    }

    /// Generate the crisp 10x10 Cobalt Server pixel-art icon upscaled to 60x60 RGBA.
    fn build_window_icon() -> Option<Icon> {
        // '.' = #1a1a1a, ' ' = transparent, 'O' = #3b82f6, 'C' = #f0e6d2
        const GRID: [&str; 10] = [
            "  OOOOOO  ",
            " OOOOOOOO ",
            " O..CC..O ",
            " O......O ",
            " OC.CC.CO ",
            " OC.CC.CO ",
            " O......O ",
            " O..CC..O ",
            " OOOOOOOO ",
            "  OOOOOO  ",
        ];
        const SCALE: usize = 6;
        const SIZE: usize = 10 * SCALE;
        let mut rgba = Vec::with_capacity(SIZE * SIZE * 4);

        for y in 0..SIZE {
            let row = GRID[y / SCALE].as_bytes();
            for x in 0..SIZE {
                let px: [u8; 4] = match row[x / SCALE] {
                    b'O' => [0x3B, 0x82, 0xF6, 0xFF],
                    b'C' => [0xF0, 0xE6, 0xD2, 0xFF],
                    b'.' => [0x1A, 0x1A, 0x1A, 0xFF],
                    _ => [0x00, 0x00, 0x00, 0x00],
                };
                rgba.extend_from_slice(&px);
            }
        }
        Icon::from_rgba(rgba, SIZE as u32, SIZE as u32).ok()
    }

    fn open_external_url(url: &str) {
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return;
        }
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(url).spawn();
        #[cfg(target_os = "linux")]
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }

    #[cfg(target_os = "macos")]
    fn init_macos_menu(app_name: &str) -> Option<muda::Menu> {
        use muda::{AboutMetadata, Menu, PredefinedMenuItem, Submenu};

        let menu = Menu::new();
        let app_menu = Submenu::with_items(
            app_name,
            true,
            &[
                &PredefinedMenuItem::about(
                    None,
                    Some(AboutMetadata {
                        name: Some(format!("Cobalt 0.1 — {app_name}")),
                        version: Some("0.1".into()),
                        license: Some("MIT".into()),
                        ..Default::default()
                    }),
                ),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::services(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::hide(None),
                &PredefinedMenuItem::hide_others(None),
                &PredefinedMenuItem::show_all(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::quit(None),
            ],
        )
        .ok()?;

        let edit_menu = Submenu::with_items(
            "Edit",
            true,
            &[
                &PredefinedMenuItem::undo(None),
                &PredefinedMenuItem::redo(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::cut(None),
                &PredefinedMenuItem::copy(None),
                &PredefinedMenuItem::paste(None),
                &PredefinedMenuItem::select_all(None),
            ],
        )
        .ok()?;

        let window_menu = Submenu::with_items(
            "Window",
            true,
            &[
                &PredefinedMenuItem::minimize(None),
                &PredefinedMenuItem::fullscreen(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::close_window(None),
            ],
        )
        .ok()?;

        menu.append_items(&[&app_menu, &edit_menu, &window_menu])
            .ok()?;
        menu.init_for_nsapp();
        Some(menu)
    }

    pub fn run_gui_with_title(
        title: &str,
        app_id: &str,
        url: &str,
        on_ready: impl FnOnce(GuiCloseHandle),
        on_close: impl FnOnce() + 'static,
    ) -> Result<()> {
        let mut el_builder = EventLoopBuilder::<GuiCommand>::with_user_event();
        #[cfg(target_os = "linux")]
        {
            use tao::platform::unix::EventLoopBuilderExtUnix;
            el_builder.with_app_id(app_id);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = app_id;
        let mut event_loop = el_builder.build();
        let close_handle = GuiCloseHandle {
            proxy: event_loop.create_proxy(),
        };

        #[cfg(target_os = "macos")]
        let _menu = init_macos_menu(title.rsplit(" — ").next().unwrap_or(title));

        let bg = (10, 10, 10, 255);
        let mut win_builder = WindowBuilder::new()
            .with_title(title)
            .with_inner_size(LogicalSize::new(1360.0, 860.0))
            .with_min_inner_size(LogicalSize::new(900.0, 600.0))
            .with_background_color(bg);

        if let Some(icon) = build_window_icon() {
            win_builder = win_builder.with_window_icon(Some(icon));
        }

        let window = win_builder
            .build(&event_loop)
            .map_err(|e| anyhow!("failed to create GUI window: {e}"))?;

        let allowed_prefix = format!("{}/", url.trim_end_matches('/'));
        let allowed_exact = url.trim_end_matches('/').to_string();
        let nav_prefix = allowed_prefix.clone();
        let nav_exact = allowed_exact.clone();

        let builder = WebViewBuilder::new()
            .with_url(url)
            .with_background_color(bg)
            .with_hotkeys_zoom(true)
            .with_clipboard(true)
            .with_initialization_script("window.__COBALT_GUI__ = true;")
            .with_navigation_handler(move |target| {
                if target == nav_exact || target.starts_with(&nav_prefix) {
                    true
                } else {
                    open_external_url(&target);
                    false
                }
            })
            .with_new_window_req_handler(move |target, _features| {
                if target == allowed_exact || target.starts_with(&allowed_prefix) {
                    NewWindowResponse::Allow
                } else {
                    open_external_url(&target);
                    NewWindowResponse::Deny
                }
            });

        #[cfg(any(
            target_os = "windows",
            target_os = "macos",
            target_os = "ios",
            target_os = "android"
        ))]
        let _webview = builder
            .build(&window)
            .map_err(|e| anyhow!("failed to create webview: {e}"))?;

        #[cfg(not(any(
            target_os = "windows",
            target_os = "macos",
            target_os = "ios",
            target_os = "android"
        )))]
        let _webview = {
            use tao::platform::unix::WindowExtUnix;
            use wry::WebViewBuilderExtUnix;
            let vbox = window
                .default_vbox()
                .ok_or_else(|| anyhow!("GTK window has no default vbox"))?;
            builder
                .build_gtk(vbox)
                .map_err(|e| anyhow!("failed to create WebKitGTK webview: {e}"))?
        };

        on_ready(close_handle);

        let cleanup = RefCell::new(Some(Box::new(on_close) as Box<dyn FnOnce()>));
        let run_cleanup = || {
            if let Some(f) = cleanup.borrow_mut().take() {
                f();
            }
        };

        event_loop.run_return(|event, _, control_flow| {
            *control_flow = ControlFlow::Wait;
            match event {
                Event::WindowEvent {
                    event: WindowEvent::CloseRequested,
                    ..
                }
                | Event::UserEvent(GuiCommand::Quit) => {
                    run_cleanup();
                    *control_flow = ControlFlow::Exit;
                }
                Event::LoopDestroyed => {
                    run_cleanup();
                }
                _ => {}
            }
        });

        run_cleanup();
        Ok(())
    }

    pub fn run_gui(
        url: &str,
        on_ready: impl FnOnce(GuiCloseHandle),
        on_close: impl FnOnce() + 'static,
    ) -> Result<()> {
        run_gui_with_title("Cobalt 0.1 — Cobalt Server", "cobalt-server", url, on_ready, on_close)
    }
}

#[cfg(feature = "gui")]
pub use imp::{run_gui, run_gui_with_title};
