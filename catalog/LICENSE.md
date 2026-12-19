# Catalog license

| File | License |
|---|---|
| `landmarks.json`, `foot_template.json` | [MIT](../LICENSE) |
| `foot_template_ct.json` | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) |

`foot_template_ct.json` holds average landmark positions measured on 60 feet in the 30 CT scans of
[BoneHub/vsd-feet-seg](https://huggingface.co/datasets/BoneHub/vsd-feet-seg) (doi:10.57967/hf/10470), which is licensed
CC BY-NC-SA 4.0. The scans come from M. C. M. Fischer, *Scientific Data* 10:763, 2023
(doi:10.1038/s41597-023-02669-z). Changes made: left feet are mirrored to right, landmarks are located on the labeled bones, and
their positions are averaged.

You may use and adapt the file for non-commercial purposes if you give credit as above, say what you changed, and share your
version under the same license.
