use anyhow::{Context, Result, bail};
use byteorder::{ByteOrder, LittleEndian};
use ruzstd::decoding::StreamingDecoder;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Read;
use std::path::Path;

pub const USMAP_MAGIC: u16 = 0x30C4;
pub const USMAP_VERSION_4: u8 = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UsmapPropType {
    Byte,
    Bool,
    Int,
    Float,
    Object,
    Name,
    Delegate,
    Double,
    Array(Box<UsmapPropType>),
    Struct(String),
    Str,
    Text,
    Interface,
    MulticastDelegate,
    WeakObject,
    LazyObject,
    AssetObject,
    SoftObject,
    UInt64,
    UInt32,
    UInt16,
    Int64,
    Int16,
    Int8,
    Map(Box<UsmapPropType>, Box<UsmapPropType>),
    Set(Box<UsmapPropType>),
    Enum {
        inner: Box<UsmapPropType>,
        enum_name: String,
    },
    FieldPath,
    Optional(Box<UsmapPropType>),
    Utf8Str,
    AnsiStr,
    Unknown(u8),
}

impl UsmapPropType {
    pub fn tag(&self) -> u8 {
        match self {
            Self::Byte => 0,
            Self::Bool => 1,
            Self::Int => 2,
            Self::Float => 3,
            Self::Object => 4,
            Self::Name => 5,
            Self::Delegate => 6,
            Self::Double => 7,
            Self::Array(_) => 8,
            Self::Struct(_) => 9,
            Self::Str => 10,
            Self::Text => 11,
            Self::Interface => 12,
            Self::MulticastDelegate => 13,
            Self::WeakObject => 14,
            Self::LazyObject => 15,
            Self::AssetObject => 16,
            Self::SoftObject => 17,
            Self::UInt64 => 18,
            Self::UInt32 => 19,
            Self::UInt16 => 20,
            Self::Int64 => 21,
            Self::Int16 => 22,
            Self::Int8 => 23,
            Self::Map(_, _) => 24,
            Self::Set(_) => 25,
            Self::Enum { .. } => 26,
            Self::FieldPath => 27,
            Self::Optional(_) => 28,
            Self::Utf8Str => 29,
            Self::AnsiStr => 30,
            Self::Unknown(t) => *t,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsmapEnum {
    pub name: String,
    /// `(value, entry_name)` pairs (12 bytes each in v4: `i64` value + `i32` `name_idx`).
    pub entries: Vec<(i64, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsmapProperty {
    pub schema_idx: u16,
    pub array_dim: u8,
    pub name: String,
    pub prop_type: UsmapPropType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsmapSchema {
    pub name: String,
    pub super_type: Option<String>,
    pub prop_count: u16,
    pub properties: Vec<UsmapProperty>,
}

/// Complete UE5 `.usmap` v4 schema database — zero .NET dependency.
#[derive(Debug, Clone)]
pub struct Usmap {
    pub version: u8,
    pub names: Vec<String>,
    pub enums: Vec<UsmapEnum>,
    pub schemas: Vec<UsmapSchema>,
    schema_index: HashMap<String, usize>,
    enum_index: HashMap<String, usize>,
}

impl Usmap {
    pub fn empty() -> Self {
        Self {
            version: USMAP_VERSION_4,
            names: Vec::new(),
            enums: Vec::new(),
            schemas: Vec::new(),
            schema_index: HashMap::new(),
            enum_index: HashMap::new(),
        }
    }

    pub fn open(path: &Path) -> Result<Self> {
        let raw =
            fs::read(path).with_context(|| format!("Failed to read usmap {}", path.display()))?;
        Self::parse(&raw)
    }

    pub fn parse(raw: &[u8]) -> Result<Self> {
        let (version, payload) = decompress_usmap_payload(raw)?;
        let mut p = 0usize;
        let names = parse_usmap_names(&payload, &mut p, version)?;
        let (enums, enum_index) = parse_usmap_enums(&payload, &mut p, version, &names)?;
        let (schemas, schema_index) = parse_usmap_schemas(&payload, &mut p, &names)?;

        Ok(Self {
            version,
            names,
            enums,
            schemas,
            schema_index,
            enum_index,
        })
    }

    pub fn get_schema(&self, name: &str) -> Option<&UsmapSchema> {
        self.schema_index.get(name).map(|&i| &self.schemas[i])
    }

    pub fn get_enum(&self, name: &str) -> Option<&UsmapEnum> {
        self.enum_index.get(name).map(|&i| &self.enums[i])
    }

    /// Look up the integer value of a UE enum entry by either its full name
    /// (e.g. `"EComponentMobility::Movable"`) or bare variant name (`"Movable"`).
    pub fn enum_value(&self, enum_name: &str, entry_name: &str) -> Option<i64> {
        let e = self.get_enum(enum_name)?;
        e.entries.iter().find_map(|(val, name)| {
            let bare = name.rsplit("::").next().unwrap_or(name.as_str());
            (name == entry_name || bare == entry_name).then_some(*val)
        })
    }

    /// Flatten inheritance chain from root super down to `schema_name`, expanding static arrays
    /// (`array_dim > 1`), returning the exact ordered property list indexed by UE5 `FUnversionedHeader`.
    pub fn flattened_properties(&self, schema_name: &str) -> Vec<(String, u8, UsmapPropType)> {
        let mut chain = Vec::new();
        let mut cur = Some(schema_name);
        let mut guard = 0usize;
        while let Some(name) = cur {
            guard += 1;
            if guard > 64 {
                break;
            }
            if let Some(s) = self.get_schema(name) {
                chain.push(s);
                cur = s.super_type.as_deref();
            } else {
                break;
            }
        }
        // UE 5.6 FUnversionedStructSchema walks Struct -> GetSuperStruct() (derived-first order),
        // so slot 0 starts at the most-derived class and base-class properties follow.
        let mut out = Vec::new();
        for schema in chain {
            // Each schema contributes `prop_count` slots (including any array_dim expansions)
            let base_len = out.len();
            let mut slots: Vec<Option<(String, u8, UsmapPropType)>> =
                vec![None; schema.prop_count as usize];
            for prop in &schema.properties {
                let dim = prop.array_dim.max(1);
                for d in 0..dim {
                    let slot = prop.schema_idx as usize + d as usize;
                    if slot < slots.len() {
                        slots[slot] = Some((prop.name.clone(), d, prop.prop_type.clone()));
                    }
                }
            }
            for s in slots {
                if let Some(entry) = s {
                    out.push(entry);
                } else {
                    out.push((
                        format!("__unmapped_{}", base_len + out.len()),
                        0,
                        UsmapPropType::Unknown(255),
                    ));
                }
            }
        }
        out
    }

    /// Append a dynamic Blueprint class schema (e.g. `BC_WrcDrone_*_C`, `BC_WrcgCannon_*_C`,
    /// `BC_WrcgPhysicsSupport_*_C`, `BC_WrcgRacePropRestore_C`), matching `wr_drone.py:controller_mapping`.
    pub fn add_schema(&mut self, schema: UsmapSchema) {
        let name = schema.name.clone();
        self.ensure_name(&name);
        if let Some(ref sup) = schema.super_type {
            self.ensure_name(sup);
        }
        for p in &schema.properties {
            self.ensure_name(&p.name);
            self.ensure_prop_type_names(&p.prop_type);
        }
        if let Some(&idx) = self.schema_index.get(&name) {
            self.schemas[idx] = schema;
        } else {
            let idx = self.schemas.len();
            self.schema_index.insert(name, idx);
            self.schemas.push(schema);
        }
    }

    fn ensure_name(&mut self, s: &str) -> i32 {
        if let Some(pos) = self.names.iter().position(|n| n == s) {
            return pos as i32;
        }
        let idx = self.names.len() as i32;
        self.names.push(s.to_string());
        idx
    }

    fn ensure_prop_type_names(&mut self, pt: &UsmapPropType) {
        match pt {
            UsmapPropType::Struct(s) => {
                self.ensure_name(s);
            }
            UsmapPropType::Array(inner)
            | UsmapPropType::Set(inner)
            | UsmapPropType::Optional(inner) => self.ensure_prop_type_names(inner),
            UsmapPropType::Map(k, v) => {
                self.ensure_prop_type_names(k);
                self.ensure_prop_type_names(v);
            }
            UsmapPropType::Enum { inner, enum_name } => {
                self.ensure_prop_type_names(inner);
                self.ensure_name(enum_name);
            }
            _ => {}
        }
    }

    /// Serialize this `.usmap` as an uncompressed v4 binary (compatible with Unreal & retoc).
    pub fn to_bytes_uncompressed(&self) -> Vec<u8> {
        let mut name_map: HashMap<&str, i32> = HashMap::with_capacity(self.names.len());
        for (i, n) in self.names.iter().enumerate() {
            name_map.insert(n.as_str(), i as i32);
        }

        let mut payload = Vec::with_capacity(self.names.len() * 24);
        // 1. Names
        push_u32(&mut payload, self.names.len() as u32);
        for n in &self.names {
            let b = n.as_bytes();
            push_u16(&mut payload, b.len() as u16);
            payload.extend_from_slice(b);
        }
        // 2. Enums
        push_u32(&mut payload, self.enums.len() as u32);
        for en in &self.enums {
            let idx = *name_map.get(en.name.as_str()).unwrap_or(&-1);
            push_i32(&mut payload, idx);
            push_u16(&mut payload, en.entries.len() as u16);
            for (val, ename) in &en.entries {
                push_i64(&mut payload, *val);
                let eidx = *name_map.get(ename.as_str()).unwrap_or(&-1);
                push_i32(&mut payload, eidx);
            }
        }
        // 3. Schemas
        push_u32(&mut payload, self.schemas.len() as u32);
        for s in &self.schemas {
            let nidx = *name_map.get(s.name.as_str()).unwrap_or(&-1);
            let sidx = s
                .super_type
                .as_deref()
                .and_then(|st| name_map.get(st).copied())
                .unwrap_or(-1);
            push_i32(&mut payload, nidx);
            push_i32(&mut payload, sidx);
            push_u16(&mut payload, s.prop_count);
            push_u16(&mut payload, s.properties.len() as u16);
            for p in &s.properties {
                push_u16(&mut payload, p.schema_idx);
                payload.push(p.array_dim);
                let pidx = *name_map.get(p.name.as_str()).unwrap_or(&-1);
                push_i32(&mut payload, pidx);
                write_prop_type(&mut payload, &p.prop_type, &name_map);
            }
        }

        let mut out = Vec::with_capacity(16 + payload.len());
        push_u16(&mut out, USMAP_MAGIC);
        out.push(USMAP_VERSION_4);
        out.extend_from_slice(&[0u8; 4]); // has_versioning = 0 + padding
        out.push(0); // compression = None
        push_u32(&mut out, payload.len() as u32);
        push_u32(&mut out, payload.len() as u32);
        out.extend_from_slice(&payload);
        out
    }

    /// Compute removed/added properties between an older and newer `.usmap`.
    pub fn diff_schemas(&self, newer: &Usmap) -> BTreeMap<String, (Vec<String>, Vec<String>)> {
        let mut diffs = BTreeMap::new();
        for old_s in &self.schemas {
            let Some(new_s) = newer.get_schema(&old_s.name) else {
                continue;
            };
            let old_names: Vec<String> = old_s.properties.iter().map(|p| p.name.clone()).collect();
            let new_names: Vec<String> = new_s.properties.iter().map(|p| p.name.clone()).collect();
            if old_names != new_names {
                let removed: Vec<String> = old_names
                    .iter()
                    .filter(|n| !new_names.contains(n))
                    .cloned()
                    .collect();
                let added: Vec<String> = new_names
                    .iter()
                    .filter(|n| !old_names.contains(n))
                    .cloned()
                    .collect();
                if !removed.is_empty() || !added.is_empty() {
                    diffs.insert(old_s.name.clone(), (removed, added));
                }
            }
        }
        diffs
    }
}

fn decompress_usmap_payload(raw: &[u8]) -> Result<(u8, Vec<u8>)> {
    if raw.len() < 16 {
        bail!("usmap truncated (<16 bytes)");
    }
    let magic = LittleEndian::read_u16(&raw[0..2]);
    if magic != USMAP_MAGIC {
        bail!("Invalid usmap magic: 0x{magic:04X} (expected 0x30C4)");
    }
    let version = raw[2];
    if !(2..=4).contains(&version) {
        bail!("Unsupported usmap version {version}");
    }
    let mut cursor = 3usize;
    if version >= 3 {
        let has_versioning = raw[cursor] != 0;
        cursor += 1;
        if has_versioning {
            cursor += 8;
            let cv_count = LittleEndian::read_u32(&raw[cursor..cursor + 4]) as usize;
            cursor += 4 + cv_count * 20;
        }
        if version == 4 && !has_versioning && cursor == 4 && raw.len() >= 16 {
            let comp_at_7 = raw[7];
            let comp_sz_at_8 = LittleEndian::read_u32(&raw[8..12]) as usize;
            if comp_at_7 <= 3 && comp_sz_at_8 + 16 == raw.len() {
                cursor = 7;
            }
        }
    }
    let compression = raw[cursor];
    let comp_size = LittleEndian::read_u32(&raw[cursor + 1..cursor + 5]) as usize;
    let uncomp_size = LittleEndian::read_u32(&raw[cursor + 5..cursor + 9]) as usize;
    let payload_start = cursor + 9;
    if payload_start + comp_size > raw.len() {
        bail!(
            "usmap payload out of bounds ({payload_start} + {comp_size} > {})",
            raw.len()
        );
    }
    let comp_slice = &raw[payload_start..payload_start + comp_size];

    let payload: Vec<u8> = match compression {
        0 => comp_slice.to_vec(),
        3 => {
            let mut dec = StreamingDecoder::new(comp_slice)
                .map_err(|e| anyhow::anyhow!("Zstd header error in usmap: {e}"))?;
            let mut out = Vec::with_capacity(uncomp_size);
            dec.read_to_end(&mut out)
                .context("Failed to Zstd-decompress usmap payload")?;
            out
        }
        other => bail!("Unsupported usmap compression method {other}"),
    };
    if payload.len() != uncomp_size {
        bail!(
            "usmap decompressed size mismatch (got {}, expected {uncomp_size})",
            payload.len()
        );
    }
    Ok((version, payload))
}

fn parse_usmap_names(payload: &[u8], p: &mut usize, version: u8) -> Result<Vec<String>> {
    let name_count = read_u32(payload, p)? as usize;
    let mut names = Vec::with_capacity(name_count);
    for _ in 0..name_count {
        let len = if version >= 3 {
            read_u16(payload, p)? as usize
        } else {
            read_u8(payload, p)? as usize
        };
        if *p + len > payload.len() {
            bail!("usmap name table EOF at offset {}", *p);
        }
        names.push(String::from_utf8_lossy(&payload[*p..*p + len]).into_owned());
        *p += len;
    }
    Ok(names)
}

fn parse_usmap_enums(
    payload: &[u8],
    p: &mut usize,
    version: u8,
    names: &[String],
) -> Result<(Vec<UsmapEnum>, HashMap<String, usize>)> {
    let enum_count = read_u32(payload, p)? as usize;
    let mut enums = Vec::with_capacity(enum_count);
    let mut enum_index = HashMap::with_capacity(enum_count);
    for idx in 0..enum_count {
        let name_idx = read_i32(payload, p)?;
        let name = resolve_name(names, name_idx)?;
        let entry_count = if version >= 4 {
            read_u16(payload, p)? as usize
        } else {
            read_u8(payload, p)? as usize
        };
        let mut entries = Vec::with_capacity(entry_count);
        for i in 0..entry_count {
            if version >= 4 {
                if *p + 12 > payload.len() {
                    bail!("usmap enum table EOF");
                }
                let first_i32 = LittleEndian::read_i32(&payload[*p..*p + 4]);
                let val_i64 = LittleEndian::read_i64(&payload[*p..*p + 8]);
                let tail_i32 = LittleEndian::read_i32(&payload[*p + 8..*p + 12]);
                let (ev, en) = if tail_i32 >= 0 && (tail_i32 as usize) < names.len() {
                    (val_i64, names[tail_i32 as usize].clone())
                } else if first_i32 >= 0 && (first_i32 as usize) < names.len() {
                    let ev2 = LittleEndian::read_i64(&payload[*p + 4..*p + 12]);
                    (ev2, names[first_i32 as usize].clone())
                } else {
                    (i as i64, format!("Entry_{i}"))
                };
                *p += 12;
                entries.push((ev, en));
            } else {
                let e_name_idx = read_i32(payload, p)?;
                entries.push((i as i64, resolve_name(names, e_name_idx)?));
            }
        }
        enum_index.insert(name.clone(), idx);
        enums.push(UsmapEnum { name, entries });
    }
    Ok((enums, enum_index))
}

fn parse_usmap_schemas(
    payload: &[u8],
    p: &mut usize,
    names: &[String],
) -> Result<(Vec<UsmapSchema>, HashMap<String, usize>)> {
    let schema_count = read_u32(payload, p)? as usize;
    let mut schemas = Vec::with_capacity(schema_count);
    let mut schema_index = HashMap::with_capacity(schema_count);
    for idx in 0..schema_count {
        let name_idx = read_i32(payload, p)?;
        let super_idx = read_i32(payload, p)?;
        let prop_count = read_u16(payload, p)?;
        let serializable_count = read_u16(payload, p)? as usize;

        let name = resolve_name(names, name_idx)?;
        let super_type = if super_idx >= 0 {
            Some(resolve_name(names, super_idx)?)
        } else {
            None
        };

        let mut properties = Vec::with_capacity(serializable_count);
        for _ in 0..serializable_count {
            let schema_idx = read_u16(payload, p)?;
            let array_dim = read_u8(payload, p)?;
            let prop_name_idx = read_i32(payload, p)?;
            let prop_name = resolve_name(names, prop_name_idx)?;
            let prop_type = read_prop_type(payload, p, names)?;
            properties.push(UsmapProperty {
                schema_idx,
                array_dim,
                name: prop_name,
                prop_type,
            });
        }

        schema_index.insert(name.clone(), idx);
        schemas.push(UsmapSchema {
            name,
            super_type,
            prop_count,
            properties,
        });
    }
    Ok((schemas, schema_index))
}

fn read_prop_type(buf: &[u8], p: &mut usize, names: &[String]) -> Result<UsmapPropType> {
    let tag = read_u8(buf, p)?;
    Ok(match tag {
        0 => UsmapPropType::Byte,
        1 => UsmapPropType::Bool,
        2 => UsmapPropType::Int,
        3 => UsmapPropType::Float,
        4 => UsmapPropType::Object,
        5 => UsmapPropType::Name,
        6 => UsmapPropType::Delegate,
        7 => UsmapPropType::Double,
        8 => UsmapPropType::Array(Box::new(read_prop_type(buf, p, names)?)),
        9 => {
            let sidx = read_i32(buf, p)?;
            UsmapPropType::Struct(resolve_name(names, sidx)?)
        }
        10 => UsmapPropType::Str,
        11 => UsmapPropType::Text,
        12 => UsmapPropType::Interface,
        13 => UsmapPropType::MulticastDelegate,
        14 => UsmapPropType::WeakObject,
        15 => UsmapPropType::LazyObject,
        16 => UsmapPropType::AssetObject,
        17 => UsmapPropType::SoftObject,
        18 => UsmapPropType::UInt64,
        19 => UsmapPropType::UInt32,
        20 => UsmapPropType::UInt16,
        21 => UsmapPropType::Int64,
        22 => UsmapPropType::Int16,
        23 => UsmapPropType::Int8,
        24 => {
            let k = read_prop_type(buf, p, names)?;
            let v = read_prop_type(buf, p, names)?;
            UsmapPropType::Map(Box::new(k), Box::new(v))
        }
        25 => UsmapPropType::Set(Box::new(read_prop_type(buf, p, names)?)),
        26 => {
            let inner = read_prop_type(buf, p, names)?;
            let eidx = read_i32(buf, p)?;
            UsmapPropType::Enum {
                inner: Box::new(inner),
                enum_name: resolve_name(names, eidx)?,
            }
        }
        27 => UsmapPropType::FieldPath,
        28 => UsmapPropType::Optional(Box::new(read_prop_type(buf, p, names)?)),
        29 => UsmapPropType::Utf8Str,
        30 => UsmapPropType::AnsiStr,
        other => UsmapPropType::Unknown(other),
    })
}

fn write_prop_type(out: &mut Vec<u8>, pt: &UsmapPropType, names: &HashMap<&str, i32>) {
    out.push(pt.tag());
    match pt {
        UsmapPropType::Array(inner)
        | UsmapPropType::Set(inner)
        | UsmapPropType::Optional(inner) => write_prop_type(out, inner, names),
        UsmapPropType::Struct(s) => {
            let idx = *names.get(s.as_str()).unwrap_or(&-1);
            push_i32(out, idx);
        }
        UsmapPropType::Map(k, v) => {
            write_prop_type(out, k, names);
            write_prop_type(out, v, names);
        }
        UsmapPropType::Enum { inner, enum_name } => {
            write_prop_type(out, inner, names);
            let idx = *names.get(enum_name.as_str()).unwrap_or(&-1);
            push_i32(out, idx);
        }
        _ => {}
    }
}

fn resolve_name(names: &[String], idx: i32) -> Result<String> {
    if idx < 0 || (idx as usize) >= names.len() {
        bail!(
            "usmap name index out of bounds: {idx} (len={})",
            names.len()
        );
    }
    Ok(names[idx as usize].clone())
}

fn read_u8(buf: &[u8], p: &mut usize) -> Result<u8> {
    if *p >= buf.len() {
        bail!("Unexpected EOF reading u8");
    }
    let v = buf[*p];
    *p += 1;
    Ok(v)
}

fn read_u16(buf: &[u8], p: &mut usize) -> Result<u16> {
    if *p + 2 > buf.len() {
        bail!("Unexpected EOF reading u16");
    }
    let v = LittleEndian::read_u16(&buf[*p..*p + 2]);
    *p += 2;
    Ok(v)
}

fn read_u32(buf: &[u8], p: &mut usize) -> Result<u32> {
    if *p + 4 > buf.len() {
        bail!("Unexpected EOF reading u32");
    }
    let v = LittleEndian::read_u32(&buf[*p..*p + 4]);
    *p += 4;
    Ok(v)
}

fn read_i32(buf: &[u8], p: &mut usize) -> Result<i32> {
    if *p + 4 > buf.len() {
        bail!("Unexpected EOF reading i32");
    }
    let v = LittleEndian::read_i32(&buf[*p..*p + 4]);
    *p += 4;
    Ok(v)
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn parse_real_shipped_usmaps_and_roundtrip() {
        let root = repo_root();
        let current_path = root.join("_internal/wr_assets/native_compat/current.usmap");
        let legacy_path = root.join("_internal/wr_assets/native_compat/legacy.usmap");
        assert!(current_path.is_file(), "Missing current.usmap");
        assert!(legacy_path.is_file(), "Missing legacy.usmap");

        let current = Usmap::open(&current_path).unwrap();
        let legacy = Usmap::open(&legacy_path).unwrap();

        assert!(current.names.len() > 50_000);
        assert!(current.schemas.len() > 5_000);
        assert!(current.get_schema("StaticMeshComponent").is_some());
        assert!(
            current
                .get_schema("HierarchicalInstancedStaticMeshComponent")
                .is_some()
        );
        assert!(current.get_schema("SkyLightComponent").is_some());

        // Legacy Zstd-compressed usmap parses cleanly and diffs against current
        assert!(legacy.schemas.len() > 5_000);
        let diffs = legacy.diff_schemas(&current);
        assert!(
            !diffs.is_empty(),
            "Expected schema differences between legacy and current ACR usmaps"
        );

        // Dynamic Blueprint schema injection + binary serialization roundtrip
        let mut aug = current.clone();
        aug.add_schema(UsmapSchema {
            name: "BC_WrcDrone_Test_C".to_string(),
            super_type: Some("StaticMeshActor".to_string()),
            prop_count: 2,
            properties: vec![
                UsmapProperty {
                    schema_idx: 0,
                    array_dim: 1,
                    name: "FlightDuration".to_string(),
                    prop_type: UsmapPropType::Double,
                },
                UsmapProperty {
                    schema_idx: 1,
                    array_dim: 1,
                    name: "DroneMesh".to_string(),
                    prop_type: UsmapPropType::Object,
                },
            ],
        });
        let bytes = aug.to_bytes_uncompressed();
        let reparsed = Usmap::parse(&bytes).unwrap();
        let bp = reparsed.get_schema("BC_WrcDrone_Test_C").unwrap();
        assert_eq!(bp.properties.len(), 2);
        assert_eq!(bp.properties[0].name, "FlightDuration");
    }
}
