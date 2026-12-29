fn main() -> Result<(), embed_resource::CompilationResult> {
    println!("cargo::rerun-if-changed=assets/app.rc");
    println!("cargo::rerun-if-changed=assets/pace-binder.ico");
    embed_resource::compile(
        "assets/app.rc",
        embed_resource::ParamsIncludeDirs(["assets"]),
    )
    .manifest_required()
}
