# Talking to Brain Lab

Chat uses a small, hand-written English grammar. It turns a statement into a subject, one relation and one value. A question supplies the subject and the relations to follow. The memory has to retrieve each answer, including the intermediate names in a chain.

## Try a correction

Enter each line as a separate turn.

```text
Mira has a red key.
Sol has the blue key.
Which key does Mira have?
What about Sol?
No, it is green.
What color is Sol’s key?
Which key does Mira have?
```

The expected answers in order are **red**, **blue**, **green** and **red**. The follow-up moves focus to Sol, so the correction applies to Sol's key. A single subject can have several relations. Each relation holds one current value. Teaching a new value for the same relation replaces its earlier value.

## Supported forms

| Teach a fact | Ask for its value | Check a proposed answer |
| --- | --- | --- |
| Mira has a red key. | Which key does Mira have? | Does Mira have a red key? |
| Dante likes jazz. | What does Dante like? | Does Dante like jazz? |
| Mira owns a Fender. | What does Mira own? | Does Mira own a Fender? |
| Max is a dog. | What is Max? | Is Max a dog? |
| Dinosaurs are animals. | What are dinosaurs? | Are dinosaurs animals? |
| Dante is Rodrigo’s son. | Who is Rodrigo’s son? | Is Dante Rodrigo’s son? |

- **Item attributes.** “What color is Mira’s key?” and “What key does Mira have?” also read `has:key`. Use “Mira has a red key” to teach that attribute. “Mira’s key is red” uses the separate generic relation `key`.
- **Named relationships.** “Rodrigo’s son is Dante” and “Dante is Rodrigo’s son” both describe a link from Rodrigo to Dante. Teach each direction you need. For example, “Rodrigo is Dante’s father” adds the reverse link.
- **Classes.** After “Max is a dog” and “A dog is an animal”, try “Is Max an animal?” For a category question, teach “Mira owns a Fender”, “A Fender is a guitar” and “A guitar is an instrument”. Then ask “What kind of instrument does Mira own?” The question supplies a category to check and leaves the type for the memory to find.
- **Plurals.** Teach “Dante likes dinosaurs” and “Dinosaurs are animals”. Then ask “Does Dante like animals?” Keep the spelling consistent across links. The grammar treats `dinosaurs` and `dinosaur` as different words.

## Ask across several links

```text
Dante is Ada’s son.
Sol is Dante’s friend.
Sol likes jazz.
Who is Ada’s son’s friend?
What does Ada’s son’s friend like?
Why?
```

Here the second question starts at Ada and follows `son`, `friend` and `likes`. Change one link and ask again. For example, teach “Mira likes blues” and “Mira is Dante’s friend”. The expected answer changes from **jazz** to **blues**. Multi-link paths are for reading. Correct a particular link by stating it directly.

## Follow-ups and limits

- “What about Sol?” repeats the previous question for Sol, including any proposed answer or category. After a statement it asks for the same property. “Why?” requests an explanation and preserves the question.
- “Mira likes jazz. She has a blue key.” uses Mira as the subject of both sentences. Use a name after a named relationship or a chain, where multiple people may be in focus.
- “No, it is green.” or “No, it’s green.” replaces the last directly addressed value. A chain or category question requires an explicit correction.
- Use one word per name, relation, item or value. Letters, digits, underscores and hyphens work. Words are lowercased. The grammar reserves pronouns, articles and structural words such as `is`, `likes` and `owns`.
- Straight and curly apostrophes work. “What’s”, “who’s” and “Max’s a dog” are supported contractions. Articles are optional in “a red key”, “an animal” and similar phrases.
- Each turn accepts one sentence, up to 2,048 bytes and 24 words after contraction expansion, with a maximum of 64 bytes per word. Final punctuation is optional. Use a statement to teach and a question form to check. “Mira likes jazz?” does not teach a fact. Negatives, lists and unrecognized forms request clarification. Chat clears focus after a failed parse so that a subsequent correction cannot overwrite a stale topic.
