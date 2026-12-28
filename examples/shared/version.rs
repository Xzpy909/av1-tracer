//! What all programs show as their version.

/// The commit that the program was built from, if it is known.
pub fn commit() -> String {
    match env!("AV1_TRACER_COMMIT") {
        "" => String::new(),
        commit => format!(" ({commit})"),
    }
}

/// The name of a program with its version and commit.
pub fn title(program: &str) -> String {
    format!("{program} {}{}", env!("CARGO_PKG_VERSION"), commit())
}

/// Shows the version if the first option asks for it.
#[allow(dead_code)] // The programs that encode look for it among all options.
pub fn is_asked(program: &str) -> bool {
    let is_asked = std::env::args().nth(1).is_some_and(|a| a == "--version" || a == "-V");
    if is_asked {
        println!("{}", title(program));
    }
    is_asked
}
