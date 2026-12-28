//! What all programs show as their version.

/// The number and the codename of this version, such as `1.2.3 "Moonforge"`.
pub fn version() -> String {
    format!("{} \"{}\"", env!("CARGO_PKG_VERSION"), env!("AV1_TRACER_CODENAME"))
}

/// The commit that the program was built from, if it is known.
pub fn commit() -> String {
    match env!("AV1_TRACER_COMMIT") {
        "" => String::new(),
        commit => format!(" ({commit})"),
    }
}

/// The name of a program with its version and commit.
pub fn title(program: &str) -> String {
    format!("{program} {}{}", version(), commit())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_version_has_its_own_codename() {
        let codename = env!("AV1_TRACER_CODENAME");
        assert!(!codename.is_empty());
        let changes = include_str!("../../CHANGELOG.md");
        let titles: Vec<&str> = changes.lines().filter(|line| line.starts_with("## ")).collect();
        assert_eq!(titles[0], "## Unreleased");
        assert!(titles[1].starts_with(&format!("## {} (", version())), "{}", titles[1]);
        let quoted = format!("\"{codename}\"");
        assert_eq!(titles.iter().filter(|title| title.contains(&quoted)).count(), 1);
    }
}
