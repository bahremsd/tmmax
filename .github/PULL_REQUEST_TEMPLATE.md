## What and why

## Does any existing output change?
<!-- yes/no; if yes, list the CHANGELOG "Changed results" entry -->

- [ ] Golden tests green; no golden file changed (or the change is justified above)
- [ ] API snapshot (`tests/api`) unchanged, or the diff is intended and in the CHANGELOG
- [ ] CHANGELOG line added
- [ ] New keyword arguments are keyword-only and the default keeps the old behaviour
- [ ] No warning, print or I/O inside code that is jitted or traced
- [ ] New public names fit the vocabulary (D5) and the maintainer reviewed the name
- [ ] Tests and docstring/docs updated
- [ ] For a bug fix: a golden case recording the bug existed before the fix (`known_bug` -> `fixed_in`)
- [ ] Which layer does the new module belong to (docs/source/dev/extension_contract.rst)? `lint-imports` passes
