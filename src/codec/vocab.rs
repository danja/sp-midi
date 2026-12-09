//! Symbol table shared by codecs: ID ↔ symbol, plus section bookkeeping.

use std::collections::HashMap;
use std::ops::Range;

use super::SPECIAL_SYMBOLS;

/// An ordered symbol table built from named sections.
#[derive(Clone, Debug)]
pub struct Vocab {
    symbols: Vec<String>,
    ids: HashMap<String, usize>,
}

impl Vocab {
    /// Start a vocabulary with the shared specials at IDs 0..3.
    pub fn builder() -> VocabBuilder {
        let mut builder = VocabBuilder {
            symbols: Vec::new(),
        };
        builder.section(SPECIAL_SYMBOLS.iter().map(|s| s.to_string()));
        builder
    }

    pub fn len(&self) -> usize {
        self.symbols.len()
    }

    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }

    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }

    pub fn symbol(&self, id: usize) -> Option<&str> {
        self.symbols.get(id).map(String::as_str)
    }

    pub fn id(&self, symbol: &str) -> Option<usize> {
        self.ids.get(symbol).copied()
    }

    pub fn render(&self, tokens: &[usize]) -> String {
        tokens
            .iter()
            .map(|&id| self.symbol(id).unwrap_or("<?>"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn parse(&self, text: &str) -> Result<Vec<usize>, String> {
        text.split_whitespace()
            .map(|symbol| {
                self.id(symbol)
                    .ok_or_else(|| format!("unknown token symbol: {symbol}"))
            })
            .collect()
    }
}

pub struct VocabBuilder {
    symbols: Vec<String>,
}

impl VocabBuilder {
    /// Append a section and return its ID range.
    pub fn section(&mut self, symbols: impl IntoIterator<Item = String>) -> Range<usize> {
        let start = self.symbols.len();
        self.symbols.extend(symbols);
        start..self.symbols.len()
    }

    pub fn build(self) -> Vocab {
        let ids = self
            .symbols
            .iter()
            .enumerate()
            .map(|(id, symbol)| (symbol.clone(), id))
            .collect::<HashMap<_, _>>();
        assert_eq!(ids.len(), self.symbols.len(), "duplicate symbols in vocab");
        Vocab {
            symbols: self.symbols,
            ids,
        }
    }
}
