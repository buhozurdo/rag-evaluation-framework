# Compatibility

CI tests everything in the last column on each pull request and once a week.

| | Supported | Tested |
| --- | --- | --- |
| Python | 3.11 and newer | 3.11, 3.12, 3.13, 3.14 |
| Operating system | Any | Linux on every Python version; Windows on 3.11 and 3.14; macOS on 3.14 |
| `pydantic` | 2.7 up to, but not including, 3 | 2.7.0 and the newest 2.x |
| `PyYAML` (`[yaml]` extra) | 6.0 and newer | 6.0 and the newest |
| `openai` (`[openai]` extra) | 1.55.3 and newer | 1.55.3 and the newest |
| `anthropic` (`[anthropic]` extra) | 0.40 and newer | 0.40 and the newest |

`pydantic` is the only required dependency. Each extra is tested alone, and the built
package is tested with none of them.

LangGraph and `ai-rag-common-framework` are not dependencies. The examples run against the
newest release of each.

The oldest `pydantic` versions have no packages for the newest Python versions. Install a
newer `pydantic` there; `pip` does it by default.
