# Changes to nice-plug

This is nice-plug 0.4.2 from crates.io (ISC licence,
https://codeberg.org/RustAudio/nice-plug) with three changes, each marked
`sp-midi patch` in the source.

`src/wrapper/util/buffer_management.rs` panicked or read a null pointer when
the host sent a different number of main channels than the agreed layout, or
left a channel out. A panic there aborts the host. It now copes with more,
fewer or missing channels.

`src/wrapper/vst3/wrapper.rs` passed the previous process mode to the plugin
when the host changed it, so a plugin couldn't tell that a render was starting.

The same file's `process` took the buffers with `borrow_mut`, which panicked
when the host called `setActive` on another thread at the same moment, since
`setActive` holds the buffers while it reallocates them. That aborted the
host about one run in five of the test host's race scenario. `process` now
skips the block when the buffers are busy, as it already did when the plugin
itself was locked.

`plugin/sp-midi-vst3/examples/vst3_host.rs` checks the first one.
