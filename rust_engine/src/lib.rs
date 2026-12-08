use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

/// Split text into lowercase alphanumeric tokens.
#[pyfunction]
fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(|token| token.to_lowercase())
        .collect()
}

/// In-memory lexical retrieval index using BM25.
#[pyclass]
struct BM25Index {
    postings: HashMap<String, Vec<(usize, usize)>>,
    document_lengths: Vec<usize>,
    average_document_length: f64,
    document_count: usize,
    k1: f64,
    b: f64,
}

#[pymethods]
impl BM25Index {
    #[new]
    #[pyo3(signature = (documents, k1=1.5, b=0.75))]
    fn new(documents: Vec<String>, k1: f64, b: f64) -> PyResult<Self> {
        if documents.is_empty() {
            return Err(PyValueError::new_err("At least one document is required."));
        }

        if !k1.is_finite() || k1 <= 0.0 {
            return Err(PyValueError::new_err(
                "k1 must be a positive finite number.",
            ));
        }

        if !b.is_finite() || !(0.0..=1.0).contains(&b) {
            return Err(PyValueError::new_err("b must be between 0 and 1."));
        }

        let document_count = documents.len();

        let mut postings: HashMap<String, Vec<(usize, usize)>> = HashMap::new();

        let mut document_lengths = Vec::with_capacity(document_count);

        let mut total_length = 0usize;

        for (document_id, document) in documents.iter().enumerate() {
            let tokens = tokenize(document);
            let length = tokens.len();

            document_lengths.push(length);
            total_length += length;

            let mut frequencies: HashMap<String, usize> = HashMap::new();

            for token in tokens {
                *frequencies.entry(token).or_insert(0) += 1;
            }

            for (term, frequency) in frequencies {
                postings
                    .entry(term)
                    .or_default()
                    .push((document_id, frequency));
            }
        }

        if total_length == 0 {
            return Err(PyValueError::new_err(
                "Documents contain no searchable tokens.",
            ));
        }

        let average_document_length = total_length as f64 / document_count as f64;

        Ok(Self {
            postings,
            document_lengths,
            average_document_length,
            document_count,
            k1,
            b,
        })
    }

    /// Return ranked (document_id, BM25 score) pairs.
    #[pyo3(signature = (query, top_k=5))]
    fn search(&self, query: &str, top_k: usize) -> PyResult<Vec<(usize, f64)>> {
        if top_k == 0 {
            return Err(PyValueError::new_err("top_k must be positive."));
        }

        let query_tokens: HashSet<String> = tokenize(query).into_iter().collect();

        if query_tokens.is_empty() {
            return Err(PyValueError::new_err(
                "Query must contain searchable tokens.",
            ));
        }

        let mut scores: HashMap<usize, f64> = HashMap::new();

        let n = self.document_count as f64;

        // Sort terms for reproducible floating-point accumulation.
        let mut terms: Vec<String> = query_tokens.into_iter().collect();

        terms.sort();

        for term in terms {
            let Some(posting_list) = self.postings.get(&term) else {
                continue;
            };

            let df = posting_list.len() as f64;

            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();

            for &(document_id, frequency) in posting_list {
                let tf = frequency as f64;

                let dl = self.document_lengths[document_id] as f64;

                let normalization =
                    self.k1 * (1.0 - self.b + self.b * dl / self.average_document_length);

                let score = idf * (tf * (self.k1 + 1.0)) / (tf + normalization);

                *scores.entry(document_id).or_insert(0.0) += score;
            }
        }

        let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();

        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        ranked.truncate(top_k);

        Ok(ranked)
    }

    fn __len__(&self) -> usize {
        self.document_count
    }
}

/// Python extension module.
#[pymodule]
fn research_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tokenize, m)?)?;
    m.add_class::<BM25Index>()?;

    Ok(())
}
