# The machine description (YAML) as a gem5 config script reads it: the keys and values a unit hands its model, and the
# lanes and vector length the machine is built with. The file is the only source of the machine's values, as for Spike
# and QEMU (README, "The machine description").
import os
import sys

import yaml

YAML_NULL = "tag:yaml.org,2002:null"
RESERVED = "run_base_path"


def refuse(path, why):
    print(f"{os.path.basename(sys.argv[0])}: {path}: {why}", file=sys.stderr)
    sys.exit(1)


# The machine description as vcix_config in include/coprocessor.h defines it.
def machine_description(path):
    with open(path) as f:
        root = next(yaml.compose_all(f, Loader=yaml.SafeLoader), None)
    if root is None:
        return {}
    if not isinstance(root, yaml.MappingNode):
        refuse(path, "the top level of a machine description is a mapping")
    settings = {
        key.value: value.value
        for key, value in root.value
        if isinstance(key, yaml.ScalarNode) and isinstance(value, yaml.ScalarNode) and value.tag != YAML_NULL
    }
    if RESERVED in settings:
        refuse(path, f"{RESERVED} is the key the base path is handed to the model under; the file may not have it")
    return settings


def vlen_bits(settings, path, flag=None):
    """The CPU's VLEN: vpu_vector_length_bits of the description; a flag must equal it, else the flag, else 256."""
    return agreed(settings, path, "vpu_vector_length_bits", flag, 256)


def agreed(settings, path, key, flag, fallback):
    """The description's value of key as a number; a differing flag is refused. Without the key: the flag, else fallback."""
    if key in settings:
        if not settings[key].isdecimal():
            refuse(path, f"{key}: '{settings[key]}' is not an unsigned decimal number")
        value = int(settings[key])
        if flag is not None and flag != value:
            refuse(path, f"{key} is {value}, and the option for it says {flag}: the description is the only source")
        return value
    if flag is not None:
        settings[key] = str(flag)
        return flag
    return fallback
