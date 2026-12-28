//! Reads JSON from start to end. It builds nothing in memory, because files for films are large.

/// What is wrong with a file
pub(super) type Result<T, E = &'static str> = std::result::Result<T, E>;

const DAMAGED: &str = "the JSON file is damaged";

pub(super) struct JsonReader<'a> {
    text: &'a str,
    /// The number of bytes that were read.
    position: usize,
}

impl<'a> JsonReader<'a> {
    pub fn new(text: &'a str) -> Self {
        JsonReader { text, position: 0 }
    }

    /// The next byte that is not a space.
    fn peek(&mut self) -> Result<u8> {
        let rest = &self.text.as_bytes()[self.position..];
        let spaces = rest.iter().take_while(|byte| byte.is_ascii_whitespace()).count();
        self.position += spaces;
        rest.get(spaces).copied().ok_or(DAMAGED)
    }

    /// Goes on if the next byte is this one.
    fn accept(&mut self, byte: u8) -> Result<bool> {
        let is_next = self.peek()? == byte;
        self.position += usize::from(is_next);
        Ok(is_next)
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        self.accept(byte)?.then_some(()).ok_or(DAMAGED)
    }

    /// Reads all parts of an object or a list.
    fn parts(
        &mut self,
        [start, end]: [u8; 2],
        mut read: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.expect(start)?;
        if self.accept(end)? {
            return Ok(());
        }
        loop {
            read(self)?;
            if !self.accept(b',')? {
                return self.expect(end);
            }
        }
    }

    /// Reads an object. `read` gets the name of each value, and has to read it or skip it.
    pub fn object(&mut self, mut read: impl FnMut(&str, &mut Self) -> Result<()>) -> Result<()> {
        self.parts(*b"{}", |reader| {
            let name = reader.string()?;
            reader.expect(b':')?;
            read(name, reader)
        })
    }

    pub fn list(&mut self, read: impl FnMut(&mut Self) -> Result<()>) -> Result<()> {
        self.parts(*b"[]", read)
    }

    /// Reads a whole number, and makes sure that it is not too large.
    pub fn number(&mut self, max: u32) -> Result<u32> {
        self.peek()?;
        let rest = &self.text[self.position..];
        let is_part = |letter: char| letter.is_ascii_alphanumeric() || "+-.".contains(letter);
        let length = rest.find(|letter| !is_part(letter)).unwrap_or(rest.len());
        self.position += length;
        let number: f64 = rest[..length].parse().map_err(|_| DAMAGED)?;
        if number.fract() != 0.0 || !(0.0..=f64::from(max)).contains(&number) {
            return Err("a number in the JSON file is too large or not a whole one");
        }
        Ok(number as u32)
    }

    pub fn numbers(&mut self, max: u32) -> Result<Vec<u32>> {
        let mut numbers = Vec::new();
        self.list(|reader| {
            numbers.push(reader.number(max)?);
            Ok(())
        })?;
        Ok(numbers)
    }

    /// Gives a string as it is in the file, with its escape codes.
    fn string(&mut self) -> Result<&'a str> {
        self.expect(b'"')?;
        let rest = &self.text[self.position..];
        let mut is_escaped = false;
        let length = rest.bytes().position(|byte| {
            let is_end = byte == b'"' && !is_escaped;
            is_escaped = byte == b'\\' && !is_escaped;
            is_end
        });
        let length = length.ok_or(DAMAGED)?;
        self.position += length + 1;
        Ok(&rest[..length])
    }

    /// Skips a value of any kind. This does not look for mistakes in it.
    pub fn skip(&mut self) -> Result<()> {
        let mut depth = 0;
        loop {
            match self.peek()? {
                b'"' => {
                    self.string()?;
                }
                b'{' | b'[' => {
                    depth += 1;
                    self.position += 1;
                    continue;
                }
                b'}' | b']' if depth > 0 => {
                    depth -= 1;
                    self.position += 1;
                }
                b',' | b':' if depth > 0 => {
                    self.position += 1;
                    continue;
                }
                b'}' | b']' | b',' | b':' => return Err(DAMAGED),
                _ => {
                    let rest = &self.text[self.position..];
                    let is_end =
                        |letter: char| letter.is_whitespace() || ",:]}\"[{".contains(letter);
                    self.position += rest.find(is_end).unwrap_or(rest.len());
                }
            }
            if depth == 0 {
                return Ok(());
            }
        }
    }

    /// Makes sure that nothing is left.
    pub fn finish(mut self) -> Result<()> {
        self.peek().is_err().then_some(()).ok_or(DAMAGED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        let text = r#" { "a\"{" : [1, 2.0,3e2 ], "b":{"c":[ {}, "]", null, -1.5 ]}, "d" : 7 } "#;
        let mut found = Vec::new();
        let mut reader = JsonReader::new(text);
        let read = |name: &str, reader: &mut JsonReader| {
            match name {
                r#"a\"{"# => found = reader.numbers(300)?,
                "d" => found.push(reader.number(7)?),
                _ => reader.skip()?,
            }
            Ok(())
        };
        reader.object(read).unwrap();
        assert_eq!(reader.finish(), Ok(()));
        assert_eq!(found, [1, 2, 300, 7]);
    }

    #[test]
    fn mistakes() {
        for text in ["", "{", "{\"a\":1", "{\"a\" 1}", "{\"a\":}", "{\"a\":[1}", "{a:1}", "[1]"] {
            assert!(JsonReader::new(text).object(|_, reader| reader.skip()).is_err(), "{text}");
        }
        for text in ["1.5", "-1", "256", "NaN", "inf", "\"1\"", "", "é"] {
            assert!(JsonReader::new(text).number(255).is_err(), "{text}");
        }
        assert!(JsonReader::new("[1,]").numbers(9).is_err());
        assert!(JsonReader::new("}").finish().is_err());
    }
}
