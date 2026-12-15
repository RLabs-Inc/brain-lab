//! Controlled English for the chat experiment. The parser supplies the
//! relation path. Only the interpreter can look up its intermediate values.

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Query {
    pub(super) subject: String,
    pub(super) path: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Intent {
    Teach(Query, String),
    Ask(Query),
    Check(Query, String),
    Kind(Query, String),
    Why,
}

#[derive(Clone, Default)]
pub(super) struct Focus {
    // Keep a question template. A statement's answer never enters the template.
    previous: Option<Intent>,
}

const SYNTAX: &str =
    "Could you rephrase that? Try “Mira has a red key.” or “Which key does Mira have?”";
const SUBJECT: &str = "Who do you mean? Please use a name.";
const SLOT: &str = "Which fact should I change? Please say the whole statement.";

// The grammar reserves structural words so a partial question or negation
// cannot silently become a new name, role, or answer.
fn atom(word: &str) -> Result<&str, String> {
    const RESERVED: &[&str] = &[
        "a", "an", "the", "is", "are", "am", "was", "has", "have", "like", "likes", "own", "owns",
        "do", "does", "what", "which", "who", "whose", "where", "why", "when", "how", "can",
        "will", "not", "never", "no", "yes", "neither", "nor", "and", "or", "i", "me", "my", "you",
        "your", "we", "our", "us", "he", "him", "his", "she", "her", "it", "its", "they", "them",
        "their", "this", "that", "these", "those",
    ];
    if RESERVED.contains(&word)
        || !word.chars().any(char::is_alphanumeric)
        || !word
            .chars()
            .all(|c| c.is_alphanumeric() || c == '-' || c == '_')
    {
        return Err(SYNTAX.into());
    }
    Ok(word)
}

fn article_free<'a>(words: &'a [&str]) -> &'a [&'a str] {
    match words {
        ["a" | "an" | "the", rest @ ..] => rest,
        _ => words,
    }
}

fn value(words: &[&str]) -> Result<String, String> {
    match article_free(words) {
        [word] => Ok(atom(word)?.into()),
        _ => Err(SYNTAX.into()),
    }
}

fn property(item: &str) -> Result<String, String> {
    Ok(format!("has:{}", atom(item)?))
}

fn possession(words: &[&str]) -> Result<(String, String), String> {
    match article_free(words) {
        [v, item] => Ok((property(item)?, atom(v)?.into())),
        _ => Err(SYNTAX.into()),
    }
}

fn possessive(word: &str) -> Result<&str, String> {
    atom(word.strip_suffix("'s").ok_or(SYNTAX)?)
}

impl Focus {
    fn last(&self) -> Option<&Query> {
        match self.previous.as_ref()? {
            Intent::Ask(q) | Intent::Check(q, _) | Intent::Kind(q, _) => Some(q),
            _ => None,
        }
    }

    fn subject(&self, word: &str) -> Result<String, String> {
        if matches!(word, "she" | "he" | "they" | "it") {
            // A named relationship mentions two possible people. Avoid guessing
            // which one a pronoun selects, including after a chain of relations.
            let q = self.last().ok_or(SUBJECT)?;
            if let [slot] = q.path.as_slice() {
                if slot == "is"
                    || (word != "it"
                        && (matches!(slot.as_str(), "likes" | "owns") || slot.starts_with("has:")))
                {
                    return Ok(q.subject.clone());
                }
            }
            return Err(SUBJECT.into());
        }
        Ok(atom(word)?.into())
    }

    /// Read "ada's son's friend" as a root entity followed by two relations.
    fn query(&self, words: &[&str], tail: Option<&str>) -> Result<Query, String> {
        let mut path = Vec::new();
        let subject = match words {
            [who] => self.subject(who)?,
            [owner, roles @ .., role] => {
                for word in roles {
                    path.push(possessive(word)?.into());
                }
                path.push(atom(role)?.into());
                possessive(owner)?.into()
            }
            _ => return Err(SYNTAX.into()),
        };
        if let Some(relation) = tail {
            path.push(relation.into());
        }
        Ok(Query { subject, path })
    }

    fn follow_up(&self, name: &str) -> Result<Intent, String> {
        let mut intent = self
            .previous
            .clone()
            .ok_or("What would you like to know about them?")?;
        match &mut intent {
            Intent::Ask(q) | Intent::Check(q, _) | Intent::Kind(q, _) => {
                q.subject = atom(name)?.into()
            }
            _ => return Err(SUBJECT.into()),
        }
        Ok(intent)
    }

    fn identity(&self, name: &str, rhs: &[&str]) -> Result<(Query, String), String> {
        if let [owner, role] = rhs {
            if owner.ends_with("'s") {
                return Ok((self.query(&[owner, role], None)?, atom(name)?.into()));
            }
        }
        Ok((self.query(&[name], Some("is"))?, value(rhs)?))
    }

    fn read(&self, words: &[&str], question_mark: bool) -> Result<Intent, String> {
        use Intent::*;
        match words {
            ["why"] => Ok(Why),
            ["what", "about", name] => self.follow_up(name),
            ["what", "does", who @ .., verb @ ("like" | "own")] => Ok(Ask(
                self.query(who, Some(if *verb == "like" { "likes" } else { "owns" }))?
            )),
            ["what", "kind", "of", category, "does", who @ .., "own"] => {
                Ok(Kind(self.query(who, Some("owns"))?, atom(category)?.into()))
            }
            ["what" | "which", item, "does", who @ .., "have"] => {
                Ok(Ask(self.query(who, Some(&property(item)?))?))
            }
            ["what", "color" | "colour", "is", owner, item] => Ok(Ask(
                self.query(&[possessive(owner)?], Some(&property(item)?))?
            )),
            ["what" | "who", "is" | "are", who @ ..] => {
                let who = article_free(who);
                Ok(Ask(self.query(who, (who.len() == 1).then_some("is"))?))
            }
            ["does", rest @ ..] => {
                let split = rest
                    .iter()
                    .position(|w| matches!(*w, "like" | "own" | "have"))
                    .ok_or(SYNTAX)?;
                let (who, action) = rest.split_at(split);
                let (slot, v) = match action {
                    ["like", rhs @ ..] => ("likes".into(), value(rhs)?),
                    ["own", rhs @ ..] => ("owns".into(), value(rhs)?),
                    ["have", rhs @ ..] => possession(rhs)?,
                    _ => return Err(SYNTAX.into()),
                };
                Ok(Check(self.query(who, Some(&slot))?, v))
            }
            ["is", owner, role, name] if owner.ends_with("'s") => {
                Ok(Check(self.query(&[owner, role], None)?, atom(name)?.into()))
            }
            ["are", name, class] => {
                Ok(Check(self.query(&[name], Some("is"))?, atom(class)?.into()))
            }
            ["is", "a" | "an" | "the", name, rhs @ ..] | ["is", name, rhs @ ..] => {
                let (q, v) = self.identity(name, rhs)?;
                Ok(Check(q, v))
            }
            // A question-shaped statement must never train the memory.
            _ if question_mark => Err(SYNTAX.into()),
            ["no,", "it", "is", rhs @ ..] | ["no,", "it's", rhs @ ..] => {
                // Kind questions also need a class lookup beyond the owner.
                let q = match &self.previous {
                    Some(Ask(q) | Check(q, _)) if q.path.len() == 1 => q,
                    _ => return Err(SLOT.into()),
                };
                Ok(Teach(q.clone(), value(rhs)?))
            }
            [name, "has", rhs @ ..] => {
                let (slot, v) = possession(rhs)?;
                Ok(Teach(self.query(&[name], Some(&slot))?, v))
            }
            [name, slot @ ("likes" | "owns"), rhs @ ..] => {
                Ok(Teach(self.query(&[name], Some(slot))?, value(rhs)?))
            }
            [name, "are", class] => {
                Ok(Teach(self.query(&[name], Some("is"))?, atom(class)?.into()))
            }
            ["a" | "an" | "the", name, "is", rhs @ ..] | [name, "is", rhs @ ..] => {
                let (q, v) = self.identity(name, rhs)?;
                Ok(Teach(q, v))
            }
            [owner, role, "is", name] if owner.ends_with("'s") => {
                Ok(Teach(self.query(&[owner, role], None)?, atom(name)?.into()))
            }
            [name, "a" | "an" | "the", noun] if name.ends_with("'s") => Ok(Teach(
                self.query(&[name.strip_suffix("'s").ok_or(SYNTAX)?], Some("is"))?,
                atom(noun)?.into(),
            )),
            _ => Err(SYNTAX.into()),
        }
    }

    pub(super) fn parse(&mut self, sentence: &str) -> Result<Intent, String> {
        if sentence.len() > 2048 {
            return Err("Could you give me a shorter sentence?".into());
        }
        let lower = sentence.trim().to_lowercase().replace(['’', '‘'], "'");
        let line = lower.strip_suffix(['.', '?', '!']).unwrap_or(&lower);
        let mut words: Vec<_> = line.split_whitespace().collect();
        match words.first().copied() {
            Some("what's") => {
                words[0] = "what";
                words.insert(1, "is");
            }
            Some("who's") => {
                words[0] = "who";
                words.insert(1, "is");
            }
            _ => {}
        }
        if words.len() > 24 || words.iter().any(|word| word.len() > 64) {
            return Err("Please use up to 24 words and at most 64 bytes per word.".into());
        }
        let intent = self.read(&words, lower.ends_with('?'))?;
        match &intent {
            Intent::Why => {}
            Intent::Teach(q, _) => self.previous = Some(Intent::Ask(q.clone())),
            _ => self.previous = Some(intent.clone()),
        }
        Ok(intent)
    }
}

#[cfg(test)]
mod tests {
    use super::{Focus, Intent::*, Query};

    fn q(subject: &str, slots: &[&str]) -> Query {
        Query {
            subject: subject.into(),
            path: slots.iter().map(|r| r.to_string()).collect(),
        }
    }

    #[test]
    fn multiple_wordings_refer_to_the_same_slot() {
        let mut f = Focus::default();
        for (statement, question, check, who, slot, answer) in [
            (
                "Mira has a RED key.",
                "Which key does Mira have?",
                "Does Mira have the red key?",
                "mira",
                "has:key",
                "red",
            ),
            (
                "Mira likes jazz.",
                "What does Mira like?",
                "Does Mira like jazz?",
                "mira",
                "likes",
                "jazz",
            ),
            (
                "Mira owns a Fender.",
                "What does Mira own?",
                "Does Mira own a Fender?",
                "mira",
                "owns",
                "fender",
            ),
            (
                "Dante is Rodrigo’s son.",
                "Who’s Rodrigo's son?",
                "Is Rodrigo's son Dante?",
                "rodrigo",
                "son",
                "dante",
            ),
            (
                "Rodrigo's son is Dante.",
                "Who is Rodrigo’s son?",
                "Is Dante Rodrigo's son?",
                "rodrigo",
                "son",
                "dante",
            ),
        ] {
            let query = q(who, &[slot]);
            assert_eq!(f.parse(statement), Ok(Teach(query.clone(), answer.into())));
            assert_eq!(f.parse(question), Ok(Ask(query.clone())));
            assert_eq!(f.parse(check), Ok(Check(query, answer.into())));
        }
        assert_eq!(
            f.parse("What color is Mira’s key?"),
            Ok(Ask(q("mira", &["has:key"])))
        );
    }

    #[test]
    fn class_checks_and_kind_queries_leave_inference_to_memory() {
        let mut f = Focus::default();
        let query = q("max", &["is"]);
        assert_eq!(
            f.parse("Max's a dog."),
            Ok(Teach(query.clone(), "dog".into()))
        );
        assert_eq!(
            f.parse("A dog is an animal."),
            Ok(Teach(q("dog", &["is"]), "animal".into()))
        );
        assert_eq!(f.parse("What's Max?"), Ok(Ask(query.clone())));
        assert_eq!(
            f.parse("Is Max an animal?"),
            Ok(Check(query, "animal".into()))
        );
        assert_eq!(
            f.parse("What kind of instrument does Mira own?"),
            Ok(Kind(q("mira", &["owns"]), "instrument".into()))
        );
        assert_eq!(
            f.parse("What about Sol?"),
            Ok(Kind(q("sol", &["owns"]), "instrument".into()))
        );
    }

    #[test]
    fn a_path_is_read_only_and_has_no_implicit_pronoun_subject() {
        let mut f = Focus::default();
        assert_eq!(
            f.parse("What does Rodrigo’s son like?"),
            Ok(Ask(q("rodrigo", &["son", "likes"])))
        );
        let query = q("ada", &["son", "friend", "likes"]);
        assert_eq!(
            f.parse("What does Ada's son's friend like?"),
            Ok(Ask(query.clone()))
        );
        assert_eq!(
            f.parse("Does Ada's son's friend like jazz?"),
            Ok(Check(query, "jazz".into()))
        );
        assert!(f.parse("He likes blues.").is_err());
        assert!(f.parse("No, it is blues.").is_err());
        assert_eq!(
            f.parse("What about Sol?"),
            Ok(Check(q("sol", &["son", "friend", "likes"]), "jazz".into()))
        );
    }

    #[test]
    fn pronouns_and_corrections_follow_the_last_unambiguous_subject() {
        let mut f = Focus::default();
        for turn in ["She likes jazz.", "What about Sol?", "No, it's green."] {
            assert!(f.parse(turn).is_err());
        }
        f.parse("Mira likes jazz.").unwrap();
        assert_eq!(
            f.parse("She has the blue key."),
            Ok(Teach(q("mira", &["has:key"]), "blue".into()))
        );
        assert_eq!(
            f.parse("Which key does she have?"),
            Ok(Ask(q("mira", &["has:key"])))
        );
        assert_eq!(f.parse("Why?"), Ok(Why));
        assert_eq!(
            f.parse("No, it’s green."),
            Ok(Teach(q("mira", &["has:key"]), "green".into()))
        );
        assert_eq!(f.parse("What about Sol?"), Ok(Ask(q("sol", &["has:key"]))));
        assert_eq!(
            f.parse("No, it is red."),
            Ok(Teach(q("sol", &["has:key"]), "red".into()))
        );
    }

    #[test]
    fn short_synthetic_names_and_articles() {
        let mut f = Focus::default();
        assert_eq!(
            f.parse("p123 likes v123."),
            Ok(Teach(q("p123", &["likes"]), "v123".into()))
        );
        assert_eq!(
            f.parse("Who is p123's son's friend?"),
            Ok(Ask(q("p123", &["son", "friend"])))
        );
        assert_eq!(f.parse("What is a guitar?"), Ok(Ask(q("guitar", &["is"]))));
        assert_eq!(
            f.parse("Is a guitar an instrument?"),
            Ok(Check(q("guitar", &["is"]), "instrument".into()))
        );
    }

    #[test]
    fn plural_classes_preserve_the_exact_symbol_across_relations() {
        let mut f = Focus::default();
        let preference = q("dante", &["likes"]);
        let class = q("dinosaurs", &["is"]);
        assert_eq!(
            f.parse("Dante likes dinosaurs."),
            Ok(Teach(preference.clone(), "dinosaurs".into()))
        );
        assert_eq!(
            f.parse("Dinosaurs are animals."),
            Ok(Teach(class.clone(), "animals".into()))
        );
        assert_eq!(f.parse("What are dinosaurs?"), Ok(Ask(class.clone())));
        assert_eq!(
            f.parse("Are dinosaurs animals?"),
            Ok(Check(class, "animals".into()))
        );
        assert_eq!(
            f.parse("Does Dante like animals?"),
            Ok(Check(preference, "animals".into()))
        );
    }

    #[test]
    fn bounded_turns_leave_the_previous_question_intact() {
        let mut f = Focus::default();
        f.parse("What does Sol like?").unwrap();
        assert!(f.parse(&format!("{} likes jazz.", "m".repeat(65))).is_err());
        assert!(f
            .parse(&format!("Who is {} friend?", "x's ".repeat(25)))
            .is_err());
        assert!(f.parse(&"a".repeat(2049)).is_err());
        assert_eq!(f.parse("What about Mira?"), Ok(Ask(q("mira", &["likes"]))));
    }

    #[test]
    fn unsupported_input_preserves_focus() {
        let mut f = Focus::default();
        f.parse("João likes jazz").unwrap();
        for invalid in [
            "Max is not a dog.",
            "Max isn't a dog.",
            "Max is a dog?",
            "Sol has no key.",
            "Sol has the key.",
            "Sol likes jazz?",
            "She doesn't like blues.",
            "Sol does not own a Fender.",
            "What is",
            "Sol likes blues. Mira likes jazz.",
            "Sol’s owns is Dante.",
            "Sol's has:key is red.",
            "You are happy.",
            "Sol likes her.",
            "Dante is his son.",
            "No, it's green?",
            "",
        ] {
            assert!(f.parse(invalid).is_err(), "Unexpectedly parsed {invalid:?}");
        }
        assert_eq!(
            f.parse("What does he like?"),
            Ok(Ask(q("joão", &["likes"])))
        );
    }
}
