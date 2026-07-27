# GLM-5.2 EXL3 v31 source baseline

This branch starts from the exact Sparkinfer source installed in the
published GLM-5.2 EXL3 v31 runtime.

| Artifact | Identity |
| --- | --- |
| Base commit | `c3828fd7f807ce237a9ac36ef033659e6f6b6dd3` |
| Runtime image | `verdictai/glm52-exl3-sparkinfer:v31-gg-v20-sic3828fd-vllm0c79e41-cu132-sm120a` |
| Runtime index digest | `sha256:0433ae94665b769b78dd301f952d907508a3ba80bce47a1630ec20ade8812dff` |
| Linux/amd64 manifest | `sha256:90bbc355c0201445990ebcda8a1e7a302dd165c321b534eb21639c1c197703a1` |
| Wheel copy layer | `sha256:3b1844fb6a4ea24053c85cbafac0930abd861abaffb64219e0474a49c7fa40fc` |
| Installed wheel layer | `sha256:427731d7d41e07126d54cf1fc43eae56151c5440d87f3969607ce66b15362628` |
| Installed Python-source manifest | `68ef0d6cab4d54ec4595fdbcfdfdf1c69407e70ca26ad5cfe14ef9462af60acc` |

The installed wheel contains 166 Python source files. Relative to the base
commit, nine files differ and three Trellis files are added.
`v31-overlay.sha256` records those twelve integration files.

```bash
shasum -a 256 -c validation/exl3_lora/v31-overlay.sha256
```

The immutable installed-wheel layer and source-manifest digests provide the
complete package identity; the smaller overlay manifest isolates the source
that differs from the base commit.
