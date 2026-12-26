# GitHub issue rules

Every new issue has a type, a title in the form below, and the label with the same name. This applies to people and to AI agents.

**Title:** `[Type] What will be done or answered`

| Type | Use it for | The title is | Done when |
| :--- | :--- | :--- | :--- |
| `[RnD]` | An experiment, prototype or method whose result is not known yet | The question, or what will be built and tested | The question is answered with evidence, also when the answer is no |
| `[Infra]` | Tools, environments, data pipelines, repository setup | The change | It works, and the check that shows it is named |
| `[Survey]` | Reading papers, code or datasets, without running experiments | The question the reading answers | Notes are in `survey/` with a recommendation |
| `[Bug fix]` | Something that worked, or should work, and does not | What fails | The cause is known, and the failing case passes |

Examples: `[RnD] Is the room usable from quadruped height?`, `[Bug fix] GoPro frames are repeated after extraction`.

## Rules

- Write the type exactly as in the table, with one space after it. Keep the title at 90 characters or fewer, without a full stop.
- One type per issue. If two fit, choose by what ends the issue: an answer (`RnD`, `Survey`), a working tool (`Infra`) or a repaired fault (`Bug fix`).
- The body states the goal, the steps as a checklist, and **Done when**. An `RnD` issue also names its problem ID (`S-P…` or `H-P…`) and the
  result that would prove the idea wrong.
- This repository is public. Leave out private repositories, tokens and personal details.
- Issues opened before this rule (#1 and #2) keep their titles unless the user renames them.

## How it is enforced

- The forms in `.github/ISSUE_TEMPLATE/` fill in the type and the label. Blank issues are turned off on the website.
- `.github/workflows/issue-title.yml` checks every issue that is opened or edited, including those made with `gh` or the API. A good title gets
  its label. A bad one gets the label `needs-rename` and a comment, and the check fails.
- Both only work once they are on the default branch, `main`.
