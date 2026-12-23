use anyhow::{Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use std::collections::BTreeMap;

use crate::package::{read_fstring, write_fstring};
use crate::usmap::{Usmap, UsmapPropType};

/// UE 5.6 `FUnversionedHeader` — compact fragment/zero-mask encoding that replaces
/// verbose tagged property headers in cooked UE5 packages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnversionedHeader {
    pub fragments: Vec<Fragment>,
    pub zero_mask: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fragment {
    pub skip_num: u8,
    pub value_num: u8,
    pub is_last: bool,
    pub has_any_zeroes: bool,
}

impl UnversionedHeader {
    pub fn read(buf: &[u8], pos: &mut usize) -> Result<Self> {
        let mut fragments = Vec::new();
        let mut zero_mask_bits = 0usize;
        let mut has_non_zero_values = false;
        loop {
            if *pos + 2 > buf.len() {
                bail!("Unexpected EOF reading FUnversionedHeader fragment");
            }
            let packed = LittleEndian::read_u16(&buf[*pos..*pos + 2]);
            *pos += 2;
            let skip_num = (packed & 0x7F) as u8;
            let has_any_zeroes = ((packed >> 7) & 1) != 0;
            let is_last = ((packed >> 8) & 1) != 0;
            let value_num = ((packed >> 9) & 0x7F) as u8;
            if has_any_zeroes {
                zero_mask_bits += value_num as usize;
            } else if value_num > 0 {
                has_non_zero_values = true;
            }
            fragments.push(Fragment {
                skip_num,
                value_num,
                is_last,
                has_any_zeroes,
            });
            if is_last {
                break;
            }
        }
        let _ = has_non_zero_values;

        let mut zero_mask = Vec::with_capacity(zero_mask_bits);
        if zero_mask_bits > 0 {
            let num_bytes = if zero_mask_bits <= 8 {
                1
            } else if zero_mask_bits <= 16 {
                2
            } else {
                zero_mask_bits.div_ceil(32) * 4
            };
            if *pos + num_bytes > buf.len() {
                bail!("Unexpected EOF reading FUnversionedHeader zero mask ({num_bytes} bytes)");
            }
            for bit in 0..zero_mask_bits {
                let byte = buf[*pos + bit / 8];
                zero_mask.push(((byte >> (bit % 8)) & 1) != 0);
            }
            *pos += num_bytes;
        }

        Ok(Self {
            fragments,
            zero_mask,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        for frag in &self.fragments {
            let packed: u16 = (u16::from(frag.skip_num) & 0x7F)
                | (u16::from(frag.has_any_zeroes) << 7)
                | (u16::from(frag.is_last) << 8)
                | ((u16::from(frag.value_num) & 0x7F) << 9);
            out.extend_from_slice(&packed.to_le_bytes());
        }
        if !self.zero_mask.is_empty() {
            let bits = self.zero_mask.len();
            let num_bytes = if bits <= 8 {
                1
            } else if bits <= 16 {
                2
            } else {
                bits.div_ceil(32) * 4
            };
            let mut mask = vec![0u8; num_bytes];
            for (bit, &is_zero) in self.zero_mask.iter().enumerate() {
                if is_zero {
                    mask[bit / 8] |= 1 << (bit % 8);
                }
            }
            out.extend_from_slice(&mask);
        }
    }

    /// Iterate `(schema_slot_index, is_zero)` for every serialized property slot.
    pub fn slots(&self) -> Vec<(usize, bool)> {
        let mut out = Vec::new();
        let mut schema_idx = 0usize;
        let mut z_cursor = 0usize;
        for frag in &self.fragments {
            schema_idx += frag.skip_num as usize;
            for _ in 0..frag.value_num {
                let is_zero = if frag.has_any_zeroes {
                    let z = self.zero_mask.get(z_cursor).copied().unwrap_or(false);
                    z_cursor += 1;
                    z
                } else {
                    false
                };
                out.push((schema_idx, is_zero));
                schema_idx += 1;
            }
        }
        out
    }

    /// Construct a minimal `FUnversionedHeader` from sorted `(schema_slot, is_zero)` entries.
    pub fn from_slots(entries: &[(usize, bool)]) -> Self {
        if entries.is_empty() {
            return Self {
                fragments: vec![Fragment {
                    skip_num: 0,
                    value_num: 0,
                    is_last: true,
                    has_any_zeroes: false,
                }],
                zero_mask: Vec::new(),
            };
        }

        let mut fragments = Vec::new();
        let mut zero_mask = Vec::new();
        let mut prev_next_slot = 0usize;
        let mut i = 0usize;
        while i < entries.len() {
            let mut skip = entries[i].0 - prev_next_slot;
            while skip > 127 {
                fragments.push(Fragment {
                    skip_num: 127,
                    value_num: 0,
                    is_last: false,
                    has_any_zeroes: false,
                });
                skip -= 127;
            }
            let run_start = i;
            let mut run_len = 1usize;
            while i + run_len < entries.len()
                && run_len < 127
                && entries[i + run_len].0 == entries[i + run_len - 1].0 + 1
            {
                run_len += 1;
            }
            let any_zero = entries[run_start..run_start + run_len]
                .iter()
                .any(|&(_, z)| z);
            if any_zero {
                for &(_, z) in &entries[run_start..run_start + run_len] {
                    zero_mask.push(z);
                }
            }
            fragments.push(Fragment {
                skip_num: skip as u8,
                value_num: run_len as u8,
                is_last: false,
                has_any_zeroes: any_zero,
            });
            prev_next_slot = entries[run_start + run_len - 1].0 + 1;
            i += run_len;
        }
        if let Some(last) = fragments.last_mut() {
            last.is_last = true;
        }
        Self {
            fragments,
            zero_mask,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TextHistory {
    /// `ETextHistoryType::None` (`-1`)
    None { culture_invariant: Option<String> },
    /// `ETextHistoryType::Base` (`0`)
    Base {
        namespace: String,
        key: String,
        source_string: String,
    },
    /// `ETextHistoryType::StringTableEntry` (`11`)
    StringTableEntry { table_id: (i32, i32), key: String },
}

#[derive(Debug, Clone, PartialEq)]
pub enum PropertyValue {
    Bool(bool),
    Byte(u8),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
    Float(f32),
    Double(f64),
    Name {
        index: i32,
        number: i32,
    },
    Str(String),
    Text {
        flags: u32,
        history: TextHistory,
    },
    Object(i32),
    SoftObject {
        package_name: (i32, i32),
        asset_name: (i32, i32),
        sub_path: String,
    },
    Vector2([f64; 2]),
    Vector2f([f32; 2]),
    Vector3([f64; 3]),
    Vector3f([f32; 3]),
    Rotator([f64; 3]),
    Quat([f64; 4]),
    IntPoint([i32; 2]),
    IntVector([i32; 3]),
    Color([u8; 4]),
    LinearColor([f32; 4]),
    Box {
        min: [f64; 3],
        max: [f64; 3],
        is_valid: u8,
    },
    Box2D {
        min: [f64; 2],
        max: [f64; 2],
        is_valid: u8,
    },
    Guid([u8; 16]),
    GameplayTagContainer(Vec<(i32, i32)>),
    PerPlatformFloat {
        cooked: u8,
        value: f32,
    },
    PerPlatformInt {
        cooked: u8,
        value: i32,
    },
    PerPlatformBool {
        cooked: u8,
        value: u8,
    },
    Optional(Option<Box<PropertyValue>>),
    Struct {
        struct_type: String,
        fields: BTreeMap<String, PropertyValue>,
    },
    Array(Vec<PropertyValue>),
    Map(Vec<(PropertyValue, PropertyValue)>),
    Zero,
}

/// Read an unversioned UE 5.6 property block directly using a `.usmap` schema —
/// completely eliminating JSON serialization!
pub fn read_unversioned_properties(
    buf: &[u8],
    pos: &mut usize,
    usmap: &Usmap,
    schema_name: &str,
) -> Result<BTreeMap<String, PropertyValue>> {
    let header = UnversionedHeader::read(buf, pos)?;
    let schema_props = usmap.flattened_properties(schema_name);
    let mut out = BTreeMap::new();

    for (slot, is_zero) in header.slots() {
        let Some((prop_name, arr_idx, prop_type)) = schema_props.get(slot) else {
            bail!(
                "Unversioned slot {slot} out of bounds for schema '{schema_name}' (max {})",
                schema_props.len()
            );
        };
        let key = if *arr_idx == 0 {
            prop_name.clone()
        } else {
            format!("{prop_name}[{arr_idx}]")
        };
        if is_zero {
            out.insert(key, PropertyValue::Zero);
        } else {
            let val = read_prop_value(buf, pos, usmap, prop_type)?;
            out.insert(key, val);
        }
    }
    Ok(out)
}

/// Write typed properties back to UE 5.6 unversioned binary format using `.usmap`.
pub fn write_unversioned_properties(
    out: &mut Vec<u8>,
    usmap: &Usmap,
    schema_name: &str,
    props: &BTreeMap<String, PropertyValue>,
) -> Result<()> {
    let schema_props = usmap.flattened_properties(schema_name);
    let mut slots = Vec::new();
    let mut values_to_write = Vec::new();

    for (slot, (prop_name, arr_idx, prop_type)) in schema_props.iter().enumerate() {
        let key = if *arr_idx == 0 {
            prop_name.clone()
        } else {
            format!("{prop_name}[{arr_idx}]")
        };
        if let Some(val) = props.get(&key) {
            let is_zero = matches!(val, PropertyValue::Zero);
            slots.push((slot, is_zero));
            if !is_zero {
                values_to_write.push((val, prop_type));
            }
        }
    }

    let header = UnversionedHeader::from_slots(&slots);
    header.write(out);
    for (val, pt) in values_to_write {
        write_prop_value(out, usmap, pt, val)?;
    }
    Ok(())
}

fn read_prop_value(
    buf: &[u8],
    pos: &mut usize,
    usmap: &Usmap,
    pt: &UsmapPropType,
) -> Result<PropertyValue> {
    Ok(match pt {
        UsmapPropType::Bool => PropertyValue::Bool(read_u8(buf, pos)? != 0),
        UsmapPropType::Byte => PropertyValue::Byte(read_u8(buf, pos)?),
        UsmapPropType::Int8 => PropertyValue::Int8(read_u8(buf, pos)? as i8),
        UsmapPropType::Int16 => PropertyValue::Int16(read_i16(buf, pos)?),
        UsmapPropType::Int => PropertyValue::Int32(read_i32(buf, pos)?),
        UsmapPropType::Int64 => PropertyValue::Int64(read_i64(buf, pos)?),
        UsmapPropType::UInt16 => PropertyValue::UInt16(read_u16(buf, pos)?),
        UsmapPropType::UInt32 => PropertyValue::UInt32(read_u32(buf, pos)?),
        UsmapPropType::UInt64 => PropertyValue::UInt64(read_u64(buf, pos)?),
        UsmapPropType::Float => PropertyValue::Float(read_f32(buf, pos)?),
        UsmapPropType::Double => PropertyValue::Double(read_f64(buf, pos)?),
        UsmapPropType::Name => {
            let index = read_i32(buf, pos)?;
            let number = read_i32(buf, pos)?;
            PropertyValue::Name { index, number }
        }
        UsmapPropType::Str | UsmapPropType::Utf8Str | UsmapPropType::AnsiStr => {
            PropertyValue::Str(read_fstring(buf, pos)?)
        }
        UsmapPropType::Text => read_ftext(buf, pos)?,
        UsmapPropType::Object
        | UsmapPropType::WeakObject
        | UsmapPropType::Interface
        | UsmapPropType::LazyObject => PropertyValue::Object(read_i32(buf, pos)?),
        UsmapPropType::SoftObject | UsmapPropType::AssetObject => read_soft_object_path(buf, pos)?,
        UsmapPropType::Optional(inner) => {
            let is_set = read_i32(buf, pos)? != 0;
            if is_set {
                PropertyValue::Optional(Some(Box::new(read_prop_value(buf, pos, usmap, inner)?)))
            } else {
                PropertyValue::Optional(None)
            }
        }
        UsmapPropType::Enum { inner, .. } => read_prop_value(buf, pos, usmap, inner)?,
        UsmapPropType::Array(inner) => {
            let count = read_i32(buf, pos)?;
            if !(0..=10_000_000).contains(&count) {
                bail!("Invalid array count {count}");
            }
            let mut items = Vec::with_capacity(count as usize);
            for _ in 0..count {
                items.push(read_prop_value(buf, pos, usmap, inner)?);
            }
            PropertyValue::Array(items)
        }
        UsmapPropType::Set(inner) => {
            let num_remove = read_i32(buf, pos)?;
            if !(0..=10_000_000).contains(&num_remove) {
                bail!("Invalid set num_remove {num_remove}");
            }
            for _ in 0..num_remove {
                let _ = read_prop_value(buf, pos, usmap, inner)?;
            }
            let count = read_i32(buf, pos)?;
            if !(0..=10_000_000).contains(&count) {
                bail!("Invalid set count {count}");
            }
            let mut items = Vec::with_capacity(count as usize);
            for _ in 0..count {
                items.push(read_prop_value(buf, pos, usmap, inner)?);
            }
            PropertyValue::Array(items)
        }
        UsmapPropType::Map(k, v) => {
            let num_remove = read_i32(buf, pos)?;
            if !(0..=10_000_000).contains(&num_remove) {
                bail!("Invalid map num_remove {num_remove}");
            }
            for _ in 0..num_remove {
                let _ = read_prop_value(buf, pos, usmap, k)?;
            }
            let count = read_i32(buf, pos)?;
            if !(0..=10_000_000).contains(&count) {
                bail!("Invalid map count {count}");
            }
            let mut pairs = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let kv = read_prop_value(buf, pos, usmap, k)?;
                let vv = read_prop_value(buf, pos, usmap, v)?;
                pairs.push((kv, vv));
            }
            PropertyValue::Map(pairs)
        }
        UsmapPropType::Struct(sname) => read_struct_value(buf, pos, usmap, sname)?,
        other => bail!("Unsupported property binary read for type {other:?}"),
    })
}

fn read_vec3_f64(buf: &[u8], pos: &mut usize) -> Result<[f64; 3]> {
    Ok([
        read_f64(buf, pos)?,
        read_f64(buf, pos)?,
        read_f64(buf, pos)?,
    ])
}

fn read_vec2_f64(buf: &[u8], pos: &mut usize) -> Result<[f64; 2]> {
    Ok([read_f64(buf, pos)?, read_f64(buf, pos)?])
}

fn read_struct_value(
    buf: &[u8],
    pos: &mut usize,
    usmap: &Usmap,
    sname: &str,
) -> Result<PropertyValue> {
    Ok(match sname {
        "SoftObjectPath" | "SoftClassPath" => read_soft_object_path(buf, pos)?,
        "Vector2D" | "Vector2d" => PropertyValue::Vector2(read_vec2_f64(buf, pos)?),
        "Vector2f" | "DeprecateSlateVector2D" => {
            PropertyValue::Vector2f([read_f32(buf, pos)?, read_f32(buf, pos)?])
        }
        "Vector" | "Vector3d" => PropertyValue::Vector3(read_vec3_f64(buf, pos)?),
        "Vector3f" => PropertyValue::Vector3f([
            read_f32(buf, pos)?,
            read_f32(buf, pos)?,
            read_f32(buf, pos)?,
        ]),
        "Rotator" | "Rotator3d" => PropertyValue::Rotator(read_vec3_f64(buf, pos)?),
        "Quat" | "Quat4d" => PropertyValue::Quat([
            read_f64(buf, pos)?,
            read_f64(buf, pos)?,
            read_f64(buf, pos)?,
            read_f64(buf, pos)?,
        ]),
        "IntPoint" | "Int32Point" => {
            PropertyValue::IntPoint([read_i32(buf, pos)?, read_i32(buf, pos)?])
        }
        "IntVector" => PropertyValue::IntVector([
            read_i32(buf, pos)?,
            read_i32(buf, pos)?,
            read_i32(buf, pos)?,
        ]),
        "Color" => PropertyValue::Color([
            read_u8(buf, pos)?,
            read_u8(buf, pos)?,
            read_u8(buf, pos)?,
            read_u8(buf, pos)?,
        ]),
        "LinearColor" => PropertyValue::LinearColor([
            read_f32(buf, pos)?,
            read_f32(buf, pos)?,
            read_f32(buf, pos)?,
            read_f32(buf, pos)?,
        ]),
        "Box" | "Box3d" => PropertyValue::Box {
            min: read_vec3_f64(buf, pos)?,
            max: read_vec3_f64(buf, pos)?,
            is_valid: read_u8(buf, pos)?,
        },
        "Box2D" | "Box2d" => PropertyValue::Box2D {
            min: read_vec2_f64(buf, pos)?,
            max: read_vec2_f64(buf, pos)?,
            is_valid: read_u8(buf, pos)?,
        },
        "Guid" => {
            if *pos + 16 > buf.len() {
                bail!("Unexpected EOF reading Guid");
            }
            let mut g = [0u8; 16];
            g.copy_from_slice(&buf[*pos..*pos + 16]);
            *pos += 16;
            PropertyValue::Guid(g)
        }
        "DateTime" | "Timespan" => PropertyValue::Int64(read_i64(buf, pos)?),
        "FrameNumber" => PropertyValue::Int32(read_i32(buf, pos)?),
        "GameplayTagContainer" => read_gameplay_tag_container(buf, pos)?,
        "PerPlatformFloat" => PropertyValue::PerPlatformFloat {
            cooked: read_u8(buf, pos)?,
            value: read_f32(buf, pos)?,
        },
        "PerPlatformInt" => PropertyValue::PerPlatformInt {
            cooked: read_u8(buf, pos)?,
            value: read_i32(buf, pos)?,
        },
        "PerPlatformBool" => PropertyValue::PerPlatformBool {
            cooked: read_u8(buf, pos)?,
            value: read_u8(buf, pos)?,
        },
        _ => {
            let fields = read_unversioned_properties(buf, pos, usmap, sname)?;
            PropertyValue::Struct {
                struct_type: sname.to_string(),
                fields,
            }
        }
    })
}

fn read_gameplay_tag_container(buf: &[u8], pos: &mut usize) -> Result<PropertyValue> {
    let count = read_i32(buf, pos)?;
    if !(0..=100_000).contains(&count) {
        bail!("Invalid GameplayTagContainer count {count}");
    }
    let mut tags = Vec::with_capacity(count as usize);
    for _ in 0..count {
        tags.push((read_i32(buf, pos)?, read_i32(buf, pos)?));
    }
    Ok(PropertyValue::GameplayTagContainer(tags))
}

fn read_soft_object_path(buf: &[u8], pos: &mut usize) -> Result<PropertyValue> {
    let pkg_idx = read_i32(buf, pos)?;
    let pkg_num = read_i32(buf, pos)?;
    let asset_idx = read_i32(buf, pos)?;
    let asset_num = read_i32(buf, pos)?;
    let sub_path = read_fstring(buf, pos)?;
    Ok(PropertyValue::SoftObject {
        package_name: (pkg_idx, pkg_num),
        asset_name: (asset_idx, asset_num),
        sub_path,
    })
}

fn write_soft_object_path(
    out: &mut Vec<u8>,
    package_name: (i32, i32),
    asset_name: (i32, i32),
    sub_path: &str,
) {
    out.extend_from_slice(&package_name.0.to_le_bytes());
    out.extend_from_slice(&package_name.1.to_le_bytes());
    out.extend_from_slice(&asset_name.0.to_le_bytes());
    out.extend_from_slice(&asset_name.1.to_le_bytes());
    write_fstring(out, sub_path);
}

fn read_ftext(buf: &[u8], pos: &mut usize) -> Result<PropertyValue> {
    let flags = read_u32(buf, pos)?;
    let history_type = read_u8(buf, pos)? as i8;
    let history = match history_type {
        -1 => {
            let has_ci = read_i32(buf, pos)?;
            let culture_invariant = if has_ci != 0 {
                Some(read_fstring(buf, pos)?)
            } else {
                None
            };
            TextHistory::None { culture_invariant }
        }
        0 => {
            let namespace = read_fstring(buf, pos)?;
            let key = read_fstring(buf, pos)?;
            let source_string = read_fstring(buf, pos)?;
            TextHistory::Base {
                namespace,
                key,
                source_string,
            }
        }
        11 => {
            let idx = read_i32(buf, pos)?;
            let num = read_i32(buf, pos)?;
            let key = read_fstring(buf, pos)?;
            TextHistory::StringTableEntry {
                table_id: (idx, num),
                key,
            }
        }
        other => bail!("Unsupported FText HistoryType {other} at offset {}", *pos),
    };
    Ok(PropertyValue::Text { flags, history })
}

fn write_ftext(out: &mut Vec<u8>, flags: u32, history: &TextHistory) {
    out.extend_from_slice(&flags.to_le_bytes());
    match history {
        TextHistory::None { culture_invariant } => {
            out.push((-1i8) as u8);
            match culture_invariant {
                Some(s) => {
                    out.extend_from_slice(&1i32.to_le_bytes());
                    write_fstring(out, s);
                }
                None => out.extend_from_slice(&0i32.to_le_bytes()),
            }
        }
        TextHistory::Base {
            namespace,
            key,
            source_string,
        } => {
            out.push(0u8);
            write_fstring(out, namespace);
            write_fstring(out, key);
            write_fstring(out, source_string);
        }
        TextHistory::StringTableEntry { table_id, key } => {
            out.push(11u8);
            out.extend_from_slice(&table_id.0.to_le_bytes());
            out.extend_from_slice(&table_id.1.to_le_bytes());
            write_fstring(out, key);
        }
    }
}

fn write_prop_value(
    out: &mut Vec<u8>,
    usmap: &Usmap,
    pt: &UsmapPropType,
    val: &PropertyValue,
) -> Result<()> {
    match (pt, val) {
        (UsmapPropType::Bool, PropertyValue::Bool(b)) => out.push(u8::from(*b)),
        (UsmapPropType::Byte, PropertyValue::Byte(v)) => out.push(*v),
        (UsmapPropType::Int8, PropertyValue::Int8(v)) => out.push(*v as u8),
        (UsmapPropType::Int16, PropertyValue::Int16(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (UsmapPropType::Int, PropertyValue::Int32(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (UsmapPropType::Int64, PropertyValue::Int64(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (UsmapPropType::UInt16, PropertyValue::UInt16(v)) => {
            out.extend_from_slice(&v.to_le_bytes());
        }
        (UsmapPropType::UInt32, PropertyValue::UInt32(v)) => {
            out.extend_from_slice(&v.to_le_bytes());
        }
        (UsmapPropType::UInt64, PropertyValue::UInt64(v)) => {
            out.extend_from_slice(&v.to_le_bytes());
        }
        (UsmapPropType::Float, PropertyValue::Float(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (UsmapPropType::Double, PropertyValue::Double(v)) => {
            out.extend_from_slice(&v.to_le_bytes());
        }
        (UsmapPropType::Name, PropertyValue::Name { index, number }) => {
            out.extend_from_slice(&index.to_le_bytes());
            out.extend_from_slice(&number.to_le_bytes());
        }
        (
            UsmapPropType::Str | UsmapPropType::Utf8Str | UsmapPropType::AnsiStr,
            PropertyValue::Str(s),
        ) => {
            write_fstring(out, s);
        }
        (UsmapPropType::Text, PropertyValue::Text { flags, history }) => {
            write_ftext(out, *flags, history);
        }
        (
            UsmapPropType::Object
            | UsmapPropType::WeakObject
            | UsmapPropType::Interface
            | UsmapPropType::LazyObject,
            PropertyValue::Object(i),
        ) => out.extend_from_slice(&i.to_le_bytes()),
        (
            UsmapPropType::SoftObject | UsmapPropType::AssetObject | UsmapPropType::Struct(_),
            PropertyValue::SoftObject {
                package_name,
                asset_name,
                sub_path,
            },
        ) => write_soft_object_path(out, *package_name, *asset_name, sub_path),
        (UsmapPropType::Optional(inner), PropertyValue::Optional(opt)) => match opt {
            Some(v) => {
                out.extend_from_slice(&1i32.to_le_bytes());
                write_prop_value(out, usmap, inner, v)?;
            }
            None => out.extend_from_slice(&0i32.to_le_bytes()),
        },
        (UsmapPropType::Enum { inner, .. }, v) => write_prop_value(out, usmap, inner, v)?,
        (UsmapPropType::Array(inner), PropertyValue::Array(items)) => {
            out.extend_from_slice(&(items.len() as i32).to_le_bytes());
            for item in items {
                write_prop_value(out, usmap, inner, item)?;
            }
        }
        (UsmapPropType::Set(inner), PropertyValue::Array(items)) => {
            out.extend_from_slice(&0i32.to_le_bytes()); // NumKeysToRemove = 0
            out.extend_from_slice(&(items.len() as i32).to_le_bytes());
            for item in items {
                write_prop_value(out, usmap, inner, item)?;
            }
        }
        (UsmapPropType::Map(k, v), PropertyValue::Map(pairs)) => {
            out.extend_from_slice(&0i32.to_le_bytes()); // NumKeysToRemove = 0
            out.extend_from_slice(&(pairs.len() as i32).to_le_bytes());
            for (kv, vv) in pairs {
                write_prop_value(out, usmap, k, kv)?;
                write_prop_value(out, usmap, v, vv)?;
            }
        }
        (UsmapPropType::Struct(sname), val) => write_struct_value(out, usmap, sname, val)?,
        _ => bail!("Mismatched property type {pt:?} for value {val:?}"),
    }
    Ok(())
}

fn write_struct_value(
    out: &mut Vec<u8>,
    usmap: &Usmap,
    sname: &str,
    val: &PropertyValue,
) -> Result<()> {
    match val {
        PropertyValue::SoftObject {
            package_name,
            asset_name,
            sub_path,
        } => write_soft_object_path(out, *package_name, *asset_name, sub_path),
        PropertyValue::Vector2(a) => {
            for f in a {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        PropertyValue::Vector2f(a) => {
            for f in a {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        PropertyValue::Vector3(a) | PropertyValue::Rotator(a) => {
            for f in a {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        PropertyValue::Vector3f(a) => {
            for f in a {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        PropertyValue::Quat(q) => {
            for f in q {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        PropertyValue::IntPoint(a) => {
            for i in a {
                out.extend_from_slice(&i.to_le_bytes());
            }
        }
        PropertyValue::IntVector(a) => {
            for i in a {
                out.extend_from_slice(&i.to_le_bytes());
            }
        }
        PropertyValue::Color(c) => out.extend_from_slice(c),
        PropertyValue::LinearColor(c) => {
            for f in c {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        PropertyValue::Box { min, max, is_valid } => {
            for f in min {
                out.extend_from_slice(&f.to_le_bytes());
            }
            for f in max {
                out.extend_from_slice(&f.to_le_bytes());
            }
            out.push(*is_valid);
        }
        PropertyValue::Box2D { min, max, is_valid } => {
            for f in min {
                out.extend_from_slice(&f.to_le_bytes());
            }
            for f in max {
                out.extend_from_slice(&f.to_le_bytes());
            }
            out.push(*is_valid);
        }
        PropertyValue::Guid(g) => out.extend_from_slice(g),
        PropertyValue::Int64(v) => {
            out.extend_from_slice(&v.to_le_bytes());
        }
        PropertyValue::Int32(v) => {
            out.extend_from_slice(&v.to_le_bytes());
        }
        PropertyValue::GameplayTagContainer(tags) => {
            out.extend_from_slice(&(tags.len() as i32).to_le_bytes());
            for &(idx, num) in tags {
                out.extend_from_slice(&idx.to_le_bytes());
                out.extend_from_slice(&num.to_le_bytes());
            }
        }
        PropertyValue::PerPlatformFloat { cooked, value } => {
            out.push(*cooked);
            out.extend_from_slice(&value.to_le_bytes());
        }
        PropertyValue::PerPlatformInt { cooked, value } => {
            out.push(*cooked);
            out.extend_from_slice(&value.to_le_bytes());
        }
        PropertyValue::PerPlatformBool { cooked, value } => {
            out.push(*cooked);
            out.push(*value);
        }
        PropertyValue::Struct { fields, .. } => {
            write_unversioned_properties(out, usmap, sname, fields)?;
        }
        _ => bail!("Mismatched struct property type '{sname}' for value {val:?}"),
    }
    Ok(())
}

fn read_u8(buf: &[u8], pos: &mut usize) -> Result<u8> {
    if *pos >= buf.len() {
        bail!("EOF reading u8");
    }
    let v = buf[*pos];
    *pos += 1;
    Ok(v)
}
fn read_u16(buf: &[u8], pos: &mut usize) -> Result<u16> {
    if *pos + 2 > buf.len() {
        bail!("EOF reading u16");
    }
    let v = LittleEndian::read_u16(&buf[*pos..*pos + 2]);
    *pos += 2;
    Ok(v)
}
fn read_i16(buf: &[u8], pos: &mut usize) -> Result<i16> {
    Ok(read_u16(buf, pos)? as i16)
}
fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > buf.len() {
        bail!("EOF reading u32");
    }
    let v = LittleEndian::read_u32(&buf[*pos..*pos + 4]);
    *pos += 4;
    Ok(v)
}
fn read_i32(buf: &[u8], pos: &mut usize) -> Result<i32> {
    Ok(read_u32(buf, pos)? as i32)
}
fn read_u64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    if *pos + 8 > buf.len() {
        bail!("EOF reading u64");
    }
    let v = LittleEndian::read_u64(&buf[*pos..*pos + 8]);
    *pos += 8;
    Ok(v)
}
fn read_i64(buf: &[u8], pos: &mut usize) -> Result<i64> {
    Ok(read_u64(buf, pos)? as i64)
}
fn read_f32(buf: &[u8], pos: &mut usize) -> Result<f32> {
    Ok(f32::from_bits(read_u32(buf, pos)?))
}
fn read_f64(buf: &[u8], pos: &mut usize) -> Result<f64> {
    Ok(f64::from_bits(read_u64(buf, pos)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usmap::{UsmapProperty, UsmapSchema};

    #[test]
    fn unversioned_header_and_properties_roundtrip() {
        let mut usmap = Usmap::empty();

        usmap.add_schema(UsmapSchema {
            name: "TestActor".to_string(),
            super_type: None,
            prop_count: 4,
            properties: vec![
                UsmapProperty {
                    schema_idx: 0,
                    array_dim: 1,
                    name: "bHidden".into(),
                    prop_type: UsmapPropType::Bool,
                },
                UsmapProperty {
                    schema_idx: 1,
                    array_dim: 1,
                    name: "DrawDist".into(),
                    prop_type: UsmapPropType::Float,
                },
                UsmapProperty {
                    schema_idx: 2,
                    array_dim: 1,
                    name: "Location".into(),
                    prop_type: UsmapPropType::Struct("Vector".into()),
                },
                UsmapProperty {
                    schema_idx: 3,
                    array_dim: 1,
                    name: "Label".into(),
                    prop_type: UsmapPropType::Str,
                },
            ],
        });

        let mut props = BTreeMap::new();
        props.insert("bHidden".into(), PropertyValue::Zero);
        props.insert("DrawDist".into(), PropertyValue::Float(25000.0));
        props.insert(
            "Location".into(),
            PropertyValue::Vector3([100.0, -200.0, 50.0]),
        );
        props.insert("Label".into(), PropertyValue::Str("WrcgProp_01".into()));

        let mut bin = Vec::new();
        write_unversioned_properties(&mut bin, &usmap, "TestActor", &props).unwrap();

        let mut pos = 0;
        let decoded = read_unversioned_properties(&bin, &mut pos, &usmap, "TestActor").unwrap();
        assert_eq!(pos, bin.len());
        assert_eq!(decoded, props);
    }
}
