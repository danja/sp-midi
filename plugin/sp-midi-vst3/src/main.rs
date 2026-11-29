use nice_plug::prelude::*;
use sp_midi_vst3::SpMidiVst3;

fn main() {
    nice_export_standalone::<SpMidiVst3>();
}
