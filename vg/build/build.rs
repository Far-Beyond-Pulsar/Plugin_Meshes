//! Links the C++ runtime `meshopt` needs on Android.
//!
//! `meshopt` asks for `libstdc++` everywhere but Apple. In the Android NDK that
//! is a stub without the C++ ABI, so linking a game fails with
//! `undefined symbol: __gxx_personality_v0`. LLVM's runtime is linked
//! statically: nothing extra to package beside the game.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        // `-bundle`: the NDK's linker finds these in its own sysroot.
        println!("cargo:rustc-link-lib=static:-bundle=c++_static");
        println!("cargo:rustc-link-lib=static:-bundle=c++abi");
    }
}
