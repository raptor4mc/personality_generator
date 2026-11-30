//! A tiny expression language over trait values.
//!
//! Used for constraint conditions (`religiosity > 0.75 AND economic_left_radicalism > 0.75`),
//! unlock conditions (`egoism > 0.65 AND need_for_validation > 0.5`) and archetype rules.
//!
//! Grammar (keywords are case-insensitive):
//!
//! ```text
//! expr  := and ( OR and )*
//! and   := unary ( AND unary )*
//! unary := NOT unary | '(' expr ')' | has '(' ident ')' | ident cmp number | number cmp ident
//! cmp   := '>' | '>=' | '<' | '<=' | '==' | '!='
//! ```
//!
//! Besides a crisp truth value, an expression has a *degree* in `[0, 1]` — how deeply the
//! condition is satisfied — which the coherence pass uses as a tension score. Comparisons
//! against an absent trait are false (degree 0).

use crate::error::{Error, Result};

/// Comparison operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `==`
    Eq,
    /// `!=`
    Ne,
}

impl Cmp {
    fn flipped(self) -> Self {
        match self {
            Cmp::Gt => Cmp::Lt,
            Cmp::Ge => Cmp::Le,
            Cmp::Lt => Cmp::Gt,
            Cmp::Le => Cmp::Ge,
            other => other,
        }
    }
}

/// A single `trait <cmp> threshold` comparison.
#[derive(Clone, Copy, Debug)]
pub struct Atom {
    /// Index of the trait in the schema.
    pub trait_idx: usize,
    /// Comparison operator.
    pub cmp: Cmp,
    /// Right-hand side, in `[0, 1]`.
    pub threshold: f64,
}

impl Atom {
    /// Crisp truth value for a trait value `x`.
    pub fn holds(&self, x: f64) -> bool {
        let t = self.threshold;
        match self.cmp {
            Cmp::Gt => x > t,
            Cmp::Ge => x >= t,
            Cmp::Lt => x < t,
            Cmp::Le => x <= t,
            Cmp::Eq => (x - t).abs() < 1e-9,
            Cmp::Ne => (x - t).abs() >= 1e-9,
        }
    }

    /// Degree of satisfaction in `[0, 1]`: 0 at the threshold (or on the wrong side),
    /// 1 at the far end of the scale.
    pub fn degree(&self, x: f64) -> f64 {
        let t = self.threshold;
        match self.cmp {
            Cmp::Gt | Cmp::Ge => {
                if x > t && t < 1.0 {
                    ((x - t) / (1.0 - t)).clamp(0.0, 1.0)
                } else if x > t {
                    1.0
                } else {
                    0.0
                }
            }
            Cmp::Lt | Cmp::Le => {
                if x < t && t > 0.0 {
                    ((t - x) / t).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            Cmp::Eq | Cmp::Ne => f64::from(u8::from(self.holds(x))),
        }
    }
}

/// A compiled expression.
#[derive(Clone, Debug)]
pub enum Expr {
    /// Always true (used for rules without a gating condition).
    Always,
    /// A comparison.
    Atom(Atom),
    /// `has(trait)`: true when the (optional) trait exists for this person.
    Has(usize),
    /// Negation (crisp).
    Not(Box<Expr>),
    /// Conjunction.
    And(Vec<Expr>),
    /// Disjunction.
    Or(Vec<Expr>),
}

fn val(v: &[Option<f64>], i: usize) -> Option<f64> {
    v.get(i).copied().flatten()
}

impl Expr {
    /// Parses `src`, resolving trait names with `resolve`.
    pub fn parse(src: &str, resolve: &dyn Fn(&str) -> Option<usize>) -> Result<Self> {
        let fail = |reason: String| Error::Expression {
            expr: src.to_owned(),
            reason,
        };
        let toks = tokenize(src).map_err(fail)?;
        let mut parser = Parser {
            toks,
            pos: 0,
            resolve,
        };
        let expr = parser.or().map_err(fail)?;
        if parser.pos != parser.toks.len() {
            return Err(Error::Expression {
                expr: src.to_owned(),
                reason: "unexpected trailing tokens".to_owned(),
            });
        }
        Ok(expr)
    }

    /// Like [`Expr::parse`] but an empty/blank string yields [`Expr::Always`].
    pub fn parse_or_always(src: &str, resolve: &dyn Fn(&str) -> Option<usize>) -> Result<Self> {
        if src.trim().is_empty() {
            Ok(Expr::Always)
        } else {
            Self::parse(src, resolve)
        }
    }

    /// Crisp evaluation. Comparisons on absent traits are false.
    pub fn holds(&self, v: &[Option<f64>]) -> bool {
        match self {
            Expr::Always => true,
            Expr::Atom(a) => val(v, a.trait_idx).is_some_and(|x| a.holds(x)),
            Expr::Has(i) => val(v, *i).is_some(),
            Expr::Not(e) => !e.holds(v),
            Expr::And(es) => es.iter().all(|e| e.holds(v)),
            Expr::Or(es) => es.iter().any(|e| e.holds(v)),
        }
    }

    /// Fuzzy evaluation in `[0, 1]`: AND is `min`, OR is `max`, NOT is crisp.
    pub fn degree(&self, v: &[Option<f64>]) -> f64 {
        match self {
            Expr::Always => 1.0,
            Expr::Atom(a) => val(v, a.trait_idx).map_or(0.0, |x| a.degree(x)),
            Expr::Has(i) => f64::from(u8::from(val(v, *i).is_some())),
            Expr::Not(e) => f64::from(u8::from(!e.holds(v))),
            Expr::And(es) => es.iter().map(|e| e.degree(v)).fold(1.0, f64::min),
            Expr::Or(es) => es.iter().map(|e| e.degree(v)).fold(0.0, f64::max),
        }
    }

    /// All comparisons that appear with positive polarity (not under `NOT`).
    pub fn atoms(&self) -> Vec<Atom> {
        let mut out = Vec::new();
        self.collect_atoms(&mut out);
        out
    }

    fn collect_atoms(&self, out: &mut Vec<Atom>) {
        match self {
            Expr::Atom(a) => out.push(*a),
            Expr::And(es) | Expr::Or(es) => es.iter().for_each(|e| e.collect_atoms(out)),
            Expr::Always | Expr::Has(_) | Expr::Not(_) => {}
        }
    }

    /// Every trait index mentioned anywhere in the expression (sorted, deduplicated).
    pub fn traits(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.collect_traits(&mut out);
        out.sort_unstable();
        out.dedup();
        out
    }

    fn collect_traits(&self, out: &mut Vec<usize>) {
        match self {
            Expr::Always => {}
            Expr::Atom(a) => out.push(a.trait_idx),
            Expr::Has(i) => out.push(*i),
            Expr::Not(e) => e.collect_traits(out),
            Expr::And(es) | Expr::Or(es) => es.iter().for_each(|e| e.collect_traits(out)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Op(Cmp),
    LParen,
    RParen,
    And,
    Or,
    Not,
}

fn tokenize(src: &str) -> std::result::Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while let Some(&c) = chars.get(i) {
        let next = chars.get(i + 1).copied();
        match c {
            c if c.is_whitespace() => i += 1,
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            '>' | '<' | '=' | '!' => {
                let (op, len) = match (c, next) {
                    ('>', Some('=')) => (Cmp::Ge, 2),
                    ('>', _) => (Cmp::Gt, 1),
                    ('<', Some('=')) => (Cmp::Le, 2),
                    ('<', _) => (Cmp::Lt, 1),
                    ('=', Some('=')) => (Cmp::Eq, 2),
                    ('!', Some('=')) => (Cmp::Ne, 2),
                    _ => return Err(format!("unexpected character `{c}`")),
                };
                out.push(Tok::Op(op));
                i += len;
            }
            c if c.is_ascii_digit()
                || c == '.'
                || (c == '-' && next.is_some_and(|n| n.is_ascii_digit() || n == '.')) =>
            {
                let start = i;
                i += 1;
                while chars
                    .get(i)
                    .is_some_and(|d| d.is_ascii_digit() || *d == '.')
                {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                let n = text
                    .parse::<f64>()
                    .map_err(|_| format!("bad number `{text}`"))?;
                out.push(Tok::Num(n));
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while chars
                    .get(i)
                    .is_some_and(|d| d.is_alphanumeric() || *d == '_')
                {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                out.push(if word.eq_ignore_ascii_case("and") {
                    Tok::And
                } else if word.eq_ignore_ascii_case("or") {
                    Tok::Or
                } else if word.eq_ignore_ascii_case("not") {
                    Tok::Not
                } else {
                    Tok::Ident(word)
                });
            }
            other => return Err(format!("unexpected character `{other}`")),
        }
    }
    Ok(out)
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    resolve: &'a dyn Fn(&str) -> Option<usize>,
}

type PResult = std::result::Result<Expr, String>;

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn bump(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn lookup(&self, name: &str) -> std::result::Result<usize, String> {
        (self.resolve)(name).ok_or_else(|| format!("unknown trait `{name}`"))
    }

    fn or(&mut self) -> PResult {
        let mut parts = vec![self.and()?];
        while matches!(self.peek(), Some(Tok::Or)) {
            self.pos += 1;
            parts.push(self.and()?);
        }
        Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Expr::Or(parts)
        })
    }

    fn and(&mut self) -> PResult {
        let mut parts = vec![self.unary()?];
        while matches!(self.peek(), Some(Tok::And)) {
            self.pos += 1;
            parts.push(self.unary()?);
        }
        Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Expr::And(parts)
        })
    }

    fn unary(&mut self) -> PResult {
        match self.peek() {
            Some(Tok::Not) => {
                self.pos += 1;
                Ok(Expr::Not(Box::new(self.unary()?)))
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let inner = self.or()?;
                match self.bump() {
                    Some(Tok::RParen) => Ok(inner),
                    _ => Err("expected `)`".to_owned()),
                }
            }
            _ => self.comparison(),
        }
    }

    fn comparison(&mut self) -> PResult {
        match self.bump() {
            Some(Tok::Ident(name))
                if name.eq_ignore_ascii_case("has") && matches!(self.peek(), Some(Tok::LParen)) =>
            {
                self.pos += 1;
                let Some(Tok::Ident(target)) = self.bump() else {
                    return Err("expected a trait name inside has(...)".to_owned());
                };
                if !matches!(self.bump(), Some(Tok::RParen)) {
                    return Err("expected `)` after has(...)".to_owned());
                }
                Ok(Expr::Has(self.lookup(&target)?))
            }
            Some(Tok::Ident(name)) => {
                let Some(Tok::Op(cmp)) = self.bump() else {
                    return Err(format!("expected a comparison operator after `{name}`"));
                };
                let Some(Tok::Num(threshold)) = self.bump() else {
                    return Err(format!("expected a number after the operator for `{name}`"));
                };
                Ok(Expr::Atom(Atom {
                    trait_idx: self.lookup(&name)?,
                    cmp,
                    threshold,
                }))
            }
            Some(Tok::Num(threshold)) => {
                let Some(Tok::Op(cmp)) = self.bump() else {
                    return Err("expected a comparison operator after the number".to_owned());
                };
                let Some(Tok::Ident(name)) = self.bump() else {
                    return Err("expected a trait name after the operator".to_owned());
                };
                Ok(Expr::Atom(Atom {
                    trait_idx: self.lookup(&name)?,
                    cmp: cmp.flipped(),
                    threshold,
                }))
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(name: &str) -> Option<usize> {
        match name {
            "a" => Some(0),
            "b" => Some(1),
            "c" => Some(2),
            _ => None,
        }
    }

    #[test]
    fn parses_and_evaluates() {
        let e = Expr::parse("a > 0.5 AND (b < 0.2 or not c >= 0.9)", &resolve).unwrap();
        assert!(e.holds(&[Some(0.6), Some(0.1), Some(0.0)]));
        assert!(!e.holds(&[Some(0.4), Some(0.1), Some(0.0)]));
        assert!(e.holds(&[Some(0.6), Some(0.9), Some(0.5)]));
        assert!(!e.holds(&[Some(0.6), Some(0.9), Some(0.95)]));
    }

    #[test]
    fn degree_is_fuzzy_and_bounded() {
        let e = Expr::parse("a > 0.5 AND b > 0.5", &resolve).unwrap();
        let d = e.degree(&[Some(0.75), Some(1.0), None]);
        assert!((d - 0.5).abs() < 1e-9);
        assert_eq!(e.degree(&[Some(0.4), Some(1.0), None]), 0.0);
    }

    #[test]
    fn absent_traits_are_false_and_has_works() {
        let e = Expr::parse("has(c) AND c > 0.1", &resolve).unwrap();
        assert!(!e.holds(&[None, None, None]));
        assert!(e.holds(&[None, None, Some(0.5)]));
    }

    #[test]
    fn flipped_comparison() {
        let e = Expr::parse("0.7 < a", &resolve).unwrap();
        assert!(e.holds(&[Some(0.8)]));
        assert!(!e.holds(&[Some(0.6)]));
    }

    #[test]
    fn rejects_bad_input() {
        assert!(Expr::parse("a >", &resolve).is_err());
        assert!(Expr::parse("zzz > 0.5", &resolve).is_err());
        assert!(Expr::parse("a > 0.5 b", &resolve).is_err());
        assert!(Expr::parse("(a > 0.5", &resolve).is_err());
    }

    #[test]
    fn atoms_and_traits_are_collected() {
        let e = Expr::parse("a > 0.5 AND b < 0.2 AND has(c)", &resolve).unwrap();
        assert_eq!(e.atoms().len(), 2);
        assert_eq!(e.traits(), vec![0, 1, 2]);
    }
}
