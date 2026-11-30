{
  description = "traffic-cv: detection, tracking and counting of road traffic";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachSystem [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ] (system:
      let
        pkgs = import nixpkgs { inherit system; };
        lib = pkgs.lib;
        python = pkgs.python311;

        ortEnv = {
          ORT_LIB_LOCATION = "${lib.getLib pkgs.onnxruntime}/lib";
          ORT_PREFER_DYNAMIC_LINK = "1";
        };

        rustSrc = lib.fileset.toSource {
          root = ./rust-infer;
          fileset = lib.fileset.unions [
            ./rust-infer/Cargo.toml
            ./rust-infer/Cargo.lock
            ./rust-infer/core
            ./rust-infer/infer
            ./rust-infer/py
          ];
        };

        traffic-infer = pkgs.rustPlatform.buildRustPackage ({
          pname = "traffic-infer";
          version = "0.1.0";
          src = rustSrc;
          cargoLock.lockFile = ./rust-infer/Cargo.lock;
          buildNoDefaultFeatures = true;
          cargoBuildFlags = [ "-p" "traffic-infer" ];
          cargoTestFlags = [ "-p" "traffic-core" ];
          nativeBuildInputs = [ pkgs.pkg-config pkgs.rustPlatform.bindgenHook pkgs.clang ];
          buildInputs = [ pkgs.opencv pkgs.onnxruntime ];
          meta.mainProgram = "traffic-infer";
        } // ortEnv);

        wheelLibs = with pkgs; [ stdenv.cc.cc.lib zlib libGL glib ];
      in
      {
        packages = {
          inherit traffic-infer;
          default = traffic-infer;
        } // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          docker = pkgs.dockerTools.buildLayeredImage {
            name = "traffic-cv-rust";
            tag = "nix";
            contents = [ traffic-infer pkgs.cacert ];
            config = {
              Entrypoint = [ "${traffic-infer}/bin/traffic-infer" ];
              Cmd = [ "--help" ];
              WorkingDir = "/work";
            };
          };
        };

        apps.default = flake-utils.lib.mkApp { drv = traffic-infer; };

        checks = {
          inherit traffic-infer;
        };

        devShells.default = pkgs.mkShell ({
          packages = with pkgs; [
            python
            uv
            ruff
            rustc
            cargo
            clippy
            rustfmt
            maturin
            pkg-config
            clang
            opencv
            onnxruntime
            ffmpeg
            git
            kaggle
          ];
          LIBCLANG_PATH = "${lib.getLib pkgs.llvmPackages.libclang}/lib";
          UV_PYTHON = "${python}/bin/python3.11";
          UV_PYTHON_DOWNLOADS = "never";
          shellHook = lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
            export LD_LIBRARY_PATH="${lib.makeLibraryPath wheelLibs}:''${LD_LIBRARY_PATH:-}"
          '' + ''
            export CARGO_FEATURES_FLAGS="--no-default-features"
            echo "traffic-cv dev shell: uv sync --all-extras; cd rust-infer && cargo build --release \$CARGO_FEATURES_FLAGS"
          '';
        } // ortEnv);
      });
}
