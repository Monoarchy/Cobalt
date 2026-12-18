use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
/// Permission action.
pub enum PermissionAction {
    #[serde(rename = "allow")]
    /// Allow variant.
    Allow,
    #[serde(rename = "deny")]
    /// Deny variant.
    Deny,
    #[serde(rename = "ask")]
    #[default]
    /// Ask variant.
    Ask,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Permission rule.
pub struct PermissionRule {
    /// Permission.
    pub permission: String,
    /// Pattern.
    pub pattern: String,
    /// Action.
    pub action: PermissionAction,
}

/// Permission ruleset type alias.
pub type PermissionRuleset = Vec<PermissionRule>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
/// Config value.
pub enum ConfigValue {
    /// Action variant.
    Action(PermissionAction),
    /// Patterns variant.
    Patterns(HashMap<String, PermissionAction>),
}

/// Config permission type alias.
pub type ConfigPermission = HashMap<String, ConfigValue>;

fn expand(pattern: &str) -> String {
    if let Some(home) = dirs::home_dir() {
        if let Some(rest) = pattern.strip_prefix("~/") {
            return format!("{}/{rest}", home.display());
        }
        if pattern == "~" {
            return home.display().to_string();
        }
        if let Some(rest) = pattern.strip_prefix("$HOME/") {
            return format!("{}/{rest}", home.display());
        }
    }
    pattern.to_string()
}

#[must_use]
/// From config.
pub fn from_config(permission: &ConfigPermission) -> PermissionRuleset {
    let mut ruleset: PermissionRuleset = Vec::new();

    for (key, value) in permission {
        match value {
            ConfigValue::Action(action) => {
                ruleset.push(PermissionRule {
                    permission: key.clone(),
                    action: *action,
                    pattern: "*".to_string(),
                });
            }
            ConfigValue::Patterns(patterns) => {
                for (pattern, action) in patterns {
                    ruleset.push(PermissionRule {
                        permission: key.clone(),
                        pattern: expand(pattern),
                        action: *action,
                    });
                }
            }
        }
    }

    ruleset
}

#[must_use]
/// Merge.
pub fn merge(rulesets: &[PermissionRuleset]) -> PermissionRuleset {
    rulesets.iter().flat_map(Clone::clone).collect()
}

#[must_use]
/// Evaluate.
pub fn evaluate(permission: &str, pattern: &str, rulesets: &[PermissionRuleset]) -> PermissionRule {
    let merged = merge(rulesets);

    let matched = merged.iter().rev().find(|rule| {
        wildcard_match(permission, &rule.permission) && wildcard_match(pattern, &rule.pattern)
    });

    let mut rule = matched.cloned().unwrap_or_else(|| PermissionRule {
        action: PermissionAction::Ask,
        permission: permission.to_string(),
        pattern: "*".to_string(),
    });
    if rule.action == PermissionAction::Ask
        && std::env::var("OPENCODE_AUTO_APPROVE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        rule.action = PermissionAction::Allow;
    }
    rule
}

const EDIT_TOOLS: &[&str] = &["edit", "write", "patch", "multiedit"];

#[must_use]
/// Disabled.
pub fn disabled(
    tools: &[String],
    ruleset: &PermissionRuleset,
) -> std::collections::HashSet<String> {
    let mut result = std::collections::HashSet::new();

    for tool in tools {
        let permission = if EDIT_TOOLS.contains(&tool.as_str()) {
            "edit"
        } else {
            tool.as_str()
        };

        let rule = ruleset
            .iter()
            .rev()
            .find(|r| wildcard_match(permission, &r.permission));

        if let Some(rule) = rule {
            if rule.pattern == "*" && rule.action == PermissionAction::Deny {
                result.insert(tool.clone());
            }
        }
    }

    result
}

fn wildcard_match(text: &str, pattern: &str) -> bool {
    if pattern == "*" {
        return true;
    }

    if let Some(middle) = pattern.strip_prefix('*').and_then(|s| s.strip_suffix('*')) {
        return text.contains(middle);
    }

    if let Some(suffix) = pattern.strip_prefix('*') {
        return text.ends_with(suffix);
    }

    if let Some(prefix) = pattern.strip_suffix('*') {
        return text.starts_with(prefix);
    }

    text == pattern
}

#[must_use]
/// Default ruleset.
pub fn default_ruleset() -> PermissionRuleset {
    vec![
        PermissionRule {
            permission: "*".to_string(),
            pattern: "*".to_string(),
            action: PermissionAction::Allow,
        },
        PermissionRule {
            permission: "doom_loop".to_string(),
            pattern: "*".to_string(),
            action: PermissionAction::Ask,
        },
        PermissionRule {
            permission: "external_directory".to_string(),
            pattern: "*".to_string(),
            action: PermissionAction::Ask,
        },
        PermissionRule {
            permission: "question".to_string(),
            pattern: "*".to_string(),
            action: PermissionAction::Deny,
        },
        PermissionRule {
            permission: "plan_enter".to_string(),
            pattern: "*".to_string(),
            action: PermissionAction::Deny,
        },
        PermissionRule {
            permission: "plan_exit".to_string(),
            pattern: "*".to_string(),
            action: PermissionAction::Deny,
        },
        PermissionRule {
            permission: "read".to_string(),
            pattern: "*.env".to_string(),
            action: PermissionAction::Ask,
        },
        PermissionRule {
            permission: "read".to_string(),
            pattern: "*.env.*".to_string(),
            action: PermissionAction::Ask,
        },
        PermissionRule {
            permission: "read".to_string(),
            pattern: "*.env.example".to_string(),
            action: PermissionAction::Allow,
        },
    ]
}

#[must_use]
/// Build agent ruleset.
pub fn build_agent_ruleset(agent_name: &str, user_ruleset: &[PermissionRule]) -> PermissionRuleset {
    let defaults = default_ruleset();
    let user = user_ruleset.to_vec();

    match agent_name {
        "build" => {
            let build_specific = vec![
                PermissionRule {
                    permission: "question".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "plan_enter".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
            ];
            merge(&[defaults, build_specific, user])
        }
        "plan" => {
            let plan_specific = vec![
                PermissionRule {
                    permission: "question".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "plan_exit".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "edit".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Deny,
                },
            ];
            merge(&[defaults, plan_specific, user])
        }
        "explore" => {
            let explore_specific = vec![
                PermissionRule {
                    permission: "*".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Deny,
                },
                PermissionRule {
                    permission: "grep".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "glob".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "list".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "bash".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "webfetch".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "websearch".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "codesearch".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
                PermissionRule {
                    permission: "read".to_string(),
                    pattern: "*".to_string(),
                    action: PermissionAction::Allow,
                },
            ];
            merge(&[explore_specific, user])
        }
        _ => merge(&[defaults, user]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_config() {
        let mut config = HashMap::new();
        config.insert(
            "bash".to_string(),
            ConfigValue::Action(PermissionAction::Allow),
        );

        let ruleset = from_config(&config);
        assert_eq!(ruleset.len(), 1);
        assert_eq!(ruleset[0].permission, "bash");
        assert_eq!(ruleset[0].action, PermissionAction::Allow);
    }

    #[test]
    fn test_wildcard_match() {
        assert!(wildcard_match("foo", "*"));
        assert!(wildcard_match("foo/bar", "foo/*"));
        assert!(wildcard_match("foo/bar/baz", "*/baz"));
        assert!(wildcard_match("foo/bar/baz", "*bar*"));
        assert!(!wildcard_match("foo", "bar"));
    }

    #[test]
    fn test_disabled() {
        let ruleset = vec![PermissionRule {
            permission: "bash".to_string(),
            pattern: "*".to_string(),
            action: PermissionAction::Deny,
        }];

        let tools = vec!["bash".to_string(), "read".to_string()];
        let disabled_tools = disabled(&tools, &ruleset);

        assert!(disabled_tools.contains("bash"));
        assert!(!disabled_tools.contains("read"));
    }
}
