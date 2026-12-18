//! Audio length from a WAV or FLAC file whose header leaves the length
//! unset.
//!
//! A writer that streams its output cannot seek back to fill in the
//! length, so it writes a placeholder: WAV's RIFF and `data` sizes become
//! `0xFFFFFFFF`, FLAC's `STREAMINFO` total-sample count becomes 0. That is
//! what OpenAI's `/v1/audio/speech` returns for `response_format=wav` and
//! `flac`, and what `ffmpeg` writes to a pipe. `lofty` rejects the WAV
//! ("no data chunk") and reports 0 s for the FLAC, so these readers take
//! over when it comes back empty.
//!
//! Headers only, as for the other probes: the WAV length is the bytes
//! after the `data` chunk header divided by the byte rate, the FLAC length
//! is read off the last frame's header. Nothing is decoded, every read is
//! bounds-checked, and anything that does not parse yields `None`.
//!
//! <http://soundfile.sapp.org/doc/WaveFormat/>,
//! <https://www.rfc-editor.org/rfc/rfc9639> (FLAC)

pub(crate) fn wav_duration_seconds(audio: &[u8]) -> Option<f64> {
    if audio.get(0..4)? != b"RIFF" || audio.get(8..12)? != b"WAVE" {
        return None;
    }
    let mut byte_rate = None;
    let mut offset = 12usize;
    while let Some(header) = audio.get(offset..offset + 8) {
        let size = u32::from_le_bytes(header[4..8].try_into().ok()?) as usize;
        let body = offset + 8;
        match &header[0..4] {
            b"fmt " => {
                let rate = u32::from_le_bytes(audio.get(body + 8..body + 12)?.try_into().ok()?);
                byte_rate = Some(rate).filter(|r| *r > 0);
            }
            b"data" => {
                // An unset (or otherwise oversized) length means "to the end
                // of the file".
                let len = size.min(audio.len() - body);
                let seconds = len as f64 / f64::from(byte_rate?);
                return (seconds > 0.0).then_some(seconds);
            }
            _ => {}
        }
        offset = body.checked_add(size)?.checked_add(size & 1)?;
    }
    None
}

pub(crate) fn flac_duration_seconds(audio: &[u8]) -> Option<f64> {
    if audio.get(0..4)? != b"fLaC" {
        return None;
    }
    // The first metadata block is always STREAMINFO (34 bytes).
    let info = audio.get(8..8 + 34)?;
    if audio[4] & 0x7F != 0 {
        return None;
    }
    let min_block = u16::from_be_bytes([info[0], info[1]]);
    let max_block = u16::from_be_bytes([info[2], info[3]]);
    let sample_rate =
        (u32::from(info[10]) << 12) | (u32::from(info[11]) << 4) | (u32::from(info[12]) >> 4);
    if sample_rate == 0 {
        return None;
    }
    let declared = (u64::from(info[13] & 0x0F) << 32)
        | u64::from(u32::from_be_bytes([info[14], info[15], info[16], info[17]]));
    let total = if declared > 0 {
        declared
    } else {
        // The largest frame the block size, channel count and sample width
        // allow uncompressed (one extra bit per sample covers a stereo side
        // channel), tightened by STREAMINFO's maximum frame size when set.
        let channels = usize::from((info[12] >> 1) & 0x07) + 1;
        let bits = usize::from(((info[12] & 1) << 4) | (info[13] >> 4)) + 1;
        let bound = (usize::from(max_block) * channels * (bits + 1)).div_ceil(8) + 64;
        let declared_max =
            (usize::from(info[7]) << 16) | (usize::from(info[8]) << 8) | usize::from(info[9]);
        let max_frame = if declared_max == 0 {
            bound
        } else {
            declared_max.min(bound)
        };
        // A fixed-blocksize stream numbers frames, not samples, so its
        // position is only known when STREAMINFO names one valid block size.
        let fixed_block =
            (min_block == max_block && min_block >= 16).then_some(u64::from(min_block));
        last_frame_end_sample(audio, fixed_block, max_frame)?
    };
    let seconds = total as f64 / f64::from(sample_rate);
    // The position comes off a caller-written frame header, so a forged one
    // can claim any length. No real stream spends under a byte per second
    // of audio; anything that would is not measured at all.
    (seconds > 0.0 && seconds <= audio.len() as f64).then_some(seconds)
}
