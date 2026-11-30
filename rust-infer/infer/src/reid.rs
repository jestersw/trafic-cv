use anyhow::{Context, Result};
use opencv::core::{Mat, Rect, Size};
use opencv::imgproc;
use opencv::prelude::*;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use traffic_core::Det;

use crate::detector::execution_providers;

pub struct Reid {
    session: Session,
    input_name: String,
    output_name: String,
    pub size: i32,
    pub pad: f64,
    pub max_batch: usize,
    buf: Vec<f32>,
}

impl Reid {
    pub fn new(env: &Environment, model: &str, ep: &str, threads: usize) -> Result<Self> {
        let mut builder = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort::Error::<()>::from)?
            .with_execution_providers(execution_providers(ep)?)
            .map_err(ort::Error::<()>::from)?;
        if threads > 0 {
            builder = builder
                .with_intra_threads(threads)
                .map_err(ort::Error::<()>::from)?;
        }
        let session = builder
            .commit_from_file(model)
            .with_context(|| format!("load {model}"))?;
        let size = session
            .metadata()
            .ok()
            .and_then(|m| m.custom("size"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let input_name = session.inputs()[0].name().to_string();
        let output_name = session.outputs()[0].name().to_string();
        Ok(Self {
            session,
            input_name,
            output_name,
            size,
            pad: 0.05,
            max_batch: 64,
            buf: Vec::new(),
        })
    }

    fn crop_into(&mut self, frame: &Mat, d: &Det, slot: usize) -> Result<()> {
        let (iw, ih) = (frame.cols() as f64, frame.rows() as f64);
        let (cx, cy) = ((d[0] + d[2]) / 2.0, (d[1] + d[3]) / 2.0);
        let w = (d[2] - d[0]).max(1.0) * (1.0 + 2.0 * self.pad);
        let h = (d[3] - d[1]).max(1.0) * (1.0 + 2.0 * self.pad);
        let x1 = (cx - w / 2.0).max(0.0) as i32;
        let y1 = (cy - h / 2.0).max(0.0) as i32;
        let x2 = ((cx + w / 2.0).min(iw) as i32).max(x1 + 1);
        let y2 = ((cy + h / 2.0).min(ih) as i32).max(y1 + 1);
        let roi = Mat::roi(frame, Rect::new(x1, y1, x2 - x1, y2 - y1))?;
        let mut resized = Mat::default();
        imgproc::resize(
            &roi,
            &mut resized,
            Size::new(self.size, self.size),
            0.0,
            0.0,
            imgproc::INTER_AREA,
        )?;
        let bytes = resized.data_bytes()?;
        let plane = (self.size * self.size) as usize;
        let base = slot * 3 * plane;
        let (r, rest) = self.buf[base..base + 3 * plane].split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        for (((px, r), g), b) in bytes
            .as_chunks::<3>()
            .0
            .iter()
            .zip(r.iter_mut())
            .zip(g.iter_mut())
            .zip(b.iter_mut())
        {
            *r = px[2] as f32;
            *g = px[1] as f32;
            *b = px[0] as f32;
        }
        Ok(())
    }

    pub fn embed(&mut self, frame: &Mat, dets: &[Det]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(dets.len());
        let s = self.size as usize;
        for chunk in dets.chunks(self.max_batch) {
            self.buf.resize(chunk.len() * 3 * s * s, 0.0);
            for (i, d) in chunk.iter().enumerate() {
                self.crop_into(frame, d, i)?;
            }
            let input = TensorRef::from_array_view(([chunk.len(), 3, s, s], self.buf.as_slice()))?;
            let outputs = self
                .session
                .run(ort::inputs![self.input_name.as_str() => input])?;
            let (shape, data) = outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;
            let dim = shape[1] as usize;
            out.extend(data.chunks_exact(dim).map(|e| e.to_vec()));
        }
        Ok(out)
    }
}
