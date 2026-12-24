# GNU Make's $(shell) does not receive newly exported command-line variables.
# Single-quote each resolved Make value, including literal quotes/dollars/newlines.
nv_rs_shell_quote = '$(subst ','"'"',$(1))'
# Paths may be overridden for an explicit kernel/header tree and staging area.
KERNEL_UNAME ?= $(shell uname -r)
KERNEL_SOURCES ?= $(or $(KDIR),$(SYSSRC),/lib/modules/$(KERNEL_UNAME)/build)
KERNEL_OUTPUT ?= $(if $(SYSOUT),$(SYSOUT),$(KERNEL_SOURCES))
# A kernel built with clang (CONFIG_CC_IS_CLANG=y, e.g. CachyOS) hands clang-only flags to
# external module builds, so gcc cannot compile the C shims. Default to LLVM=1 for such kernels;
# an explicit LLVM= on the command line or in the environment is left alone.
ifeq ($(origin LLVM),undefined)
ifneq ($(shell grep -q '^CONFIG_CC_IS_CLANG=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),)
export LLVM := 1
endif
endif
ifneq ($(LLVM),)
# Kbuild accepts LLVM=/path/to/bin/ and LLVM=-<version> as well as LLVM=1.
ifneq ($(filter %/ -%,$(LLVM)),)
nv_rs_llvm_tool = $(filter %/,$(LLVM))$(1)$(filter -%,$(LLVM))
else
nv_rs_llvm_tool = $(or $(shell command -v $(1) 2>/dev/null),$(2))
endif
ifeq ($(origin LD),default)
LD := $(call nv_rs_llvm_tool,ld.lld,ld)
endif
ifeq ($(origin AR),default)
AR := $(call nv_rs_llvm_tool,llvm-ar,ar)
endif
NM ?= $(call nv_rs_llvm_tool,llvm-nm,nm)
OBJCOPY ?= $(call nv_rs_llvm_tool,llvm-objcopy,objcopy)
else
NM ?= nm
OBJCOPY ?= objcopy
endif
# Honor the active toolchain on PATH and retain the rustup fallback.
CARGO ?= $(or $(shell command -v cargo),$(wildcard $(HOME)/.cargo/bin/cargo),cargo)
# Resolve rustc via rustup (including ~/.cargo/bin when non-interactive PATH omits it),
# falling back to ~/.cargo/bin/rustc or PATH rustc. Override with RUSTC=... as before.
RUSTC ?= $(or $(shell cd $(call nv_rs_shell_quote,$(ROOT)) && PATH="$(HOME)/.cargo/bin:$$PATH" rustup which rustc 2>/dev/null),$(wildcard $(HOME)/.cargo/bin/rustc),$(shell command -v rustc))
NV_RS_ARCH ?= $(if $(ARCH),$(ARCH),$(shell uname -m))
ifneq ($(filter arm64 aarch64,$(NV_RS_ARCH)),)
RUST_KERNEL_TARGET := aarch64-unknown-none
# ARM64 kernel target (RK3588 / Ampere Altra / Apple Silicon Linux): no NEON/FP in kernel mode.
RUST_KERNEL_FLAGS := --edition=2024 --crate-type=lib --target=$(RUST_KERNEL_TARGET) \
    --emit=obj -C opt-level=2 -C panic=abort -C relocation-model=static \
    -C code-model=small -C target-feature=-neon -C force-frame-pointers=yes \
    -C overflow-checks=yes -C debuginfo=1
# Keep bounded aggregate copies in the Rust object. LLVM's AArch64 defaults
# lower even medium-sized struct moves to kernel libcalls. The object gate
# still rejects any surviving calls and any oversized stack frame.
RUST_KERNEL_FLAGS += -Cllvm-args=--max-store-memcpy=4096 -Cllvm-args=--max-store-memset=4096 \
    -Cllvm-args=--max-store-memmove=32 -Cllvm-args=--disable-memcpy-idiom -Cllvm-args=--disable-memmove-idiom
NV_RS_ARM64_ABI_MISMATCH :=
NV_RS_KERNEL_ARM64_BTI ?= $(if $(shell grep -q '^CONFIG_ARM64_BTI_KERNEL=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
NV_RS_KERNEL_ARM64_PAC ?= $(if $(shell grep -q '^CONFIG_ARM64_PTR_AUTH_KERNEL=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_ARM64_BTI)-$(NV_RS_KERNEL_ARM64_PAC),1-1)
RUST_KERNEL_FLAGS += -Z branch-protection=bti,pac-ret
NV_RS_ARM64_ABI_MISMATCH += branch-protection
export RUSTC_BOOTSTRAP := 1
else ifeq ($(NV_RS_KERNEL_ARM64_BTI),1)
RUST_KERNEL_FLAGS += -Z branch-protection=bti
NV_RS_ARM64_ABI_MISMATCH += branch-protection
export RUSTC_BOOTSTRAP := 1
else ifeq ($(NV_RS_KERNEL_ARM64_PAC),1)
RUST_KERNEL_FLAGS += -Z branch-protection=pac-ret
NV_RS_ARM64_ABI_MISMATCH += branch-protection
export RUSTC_BOOTSTRAP := 1
endif
NV_RS_KERNEL_SCS ?= $(if $(shell grep -q '^CONFIG_SHADOW_CALL_STACK=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_SCS),1)
# Match Linux arch/arm64/Makefile (KBUILD_RUSTFLAGS += -Zfixed-x18): aarch64-unknown-none
# does not support -Z sanitizer=shadow-call-stack (and mixing -Z sanitizer against prebuilt
# core/compiler_builtins fails with a sanitizer ABI mismatch on rustc 1.100.0).
RUST_KERNEL_FLAGS += -Z fixed-x18
NV_RS_ARM64_ABI_MISMATCH += fixed-x18
export RUSTC_BOOTSTRAP := 1
endif
ifneq ($(strip $(NV_RS_ARM64_ABI_MISMATCH)),)
NV_RS_COMMA := ,
NV_RS_SPACE := $(empty) $(empty)
RUST_KERNEL_FLAGS += -C unsafe-allow-abi-mismatch=$(subst $(NV_RS_SPACE),$(NV_RS_COMMA),$(strip $(NV_RS_ARM64_ABI_MISMATCH)))
endif
NV_RS_KERNEL_KCFI ?= $(if $(shell grep -q '^CONFIG_CFI_CLANG=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_KCFI),1)
RUST_KERNEL_FLAGS += -Z sanitizer=kcfi
export RUSTC_BOOTSTRAP := 1
endif
else
RUST_KERNEL_TARGET := x86_64-unknown-none
# Kernel target supplies a soft-float, no-SSE core; explicit flags document ABI.
RUST_KERNEL_FLAGS := --edition=2024 --crate-type=lib --target=$(RUST_KERNEL_TARGET) \
    --emit=obj -C opt-level=2 -C panic=abort -C relocation-model=static \
    -C code-model=kernel -C no-redzone=yes -C force-frame-pointers=yes \
    -C overflow-checks=yes -C debuginfo=1
# Auto-enable IBT flags when the target kernel has CONFIG_X86_KERNEL_IBT=y (override with NV_RS_KERNEL_IBT=0/1).
# -Z cf-protection=branch emits ENDBR64 on indirect-call targets (matching stock nv-kernel.o_binary);
# -C jump-tables=no avoids .rodata.<fn> switch tables that objtool rejects with CONFIG_OBJTOOL_WERROR=y.
# Export RUSTC_BOOTSTRAP=1 so stable/distro rustc (and rust-toolchain.toml 1.100.0) accepts
# -Z cf-protection=branch without requiring users to install a nightly toolchain.
NV_RS_KERNEL_IBT ?= $(if $(shell grep -q '^CONFIG_X86_KERNEL_IBT=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_IBT),1)
RUST_KERNEL_FLAGS += -Z cf-protection=branch -C jump-tables=no
export RUSTC_BOOTSTRAP := 1
endif
# Auto-enable Spectre-v2 return-thunk & retpoline flags when the target kernel enables them
# (avoids objtool 'naked return' / indirect-call warnings on mitigated kernels, issue #78).
NV_RS_KERNEL_RETHUNK ?= $(if $(shell grep -Eq '^CONFIG_MITIGATION_RETHUNK=y$$|^CONFIG_RETHUNK=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_RETHUNK),1)
RUST_KERNEL_FLAGS += -Z function-return=thunk-extern
export RUSTC_BOOTSTRAP := 1
endif
NV_RS_KERNEL_RETPOLINE ?= $(if $(shell grep -Eq '^CONFIG_MITIGATION_RETPOLINE=y$$|^CONFIG_RETPOLINE=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_RETPOLINE),1)
RUST_KERNEL_FLAGS += -Z retpoline-external-thunk -C jump-tables=no -C unsafe-allow-abi-mismatch=retpoline,retpoline-external-thunk
export RUSTC_BOOTSTRAP := 1
endif
# Auto-enable Straight-Line Speculation (SLS), kCFI, call padding, and 16B function alignment when configured.
NV_RS_KERNEL_SLS ?= $(if $(shell grep -Eq '^CONFIG_MITIGATION_SLS=y$$|^CONFIG_SLS=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_SLS),1)
RUST_KERNEL_FLAGS += -C target-feature=+harden-sls-ret,+harden-sls-ijmp
endif
NV_RS_KERNEL_KCFI ?= $(if $(shell grep -q '^CONFIG_CFI_CLANG=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_KCFI),1)
RUST_KERNEL_FLAGS += -Z sanitizer=kcfi
export RUSTC_BOOTSTRAP := 1
endif
# Match arch/x86/Makefile CONFIG_CALL_PADDING (required by objtool --prefix=N on call-depth-tracking kernels).
NV_RS_KERNEL_CALL_PADDING ?= $(if $(shell grep -q '^CONFIG_CALL_PADDING=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
NV_RS_KERNEL_CALL_PADDING_BYTES ?= $(or $(shell sed -n 's/^CONFIG_FUNCTION_PADDING_BYTES=\([0-9][0-9]*\)$$/\1/p' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null | head -n 1),16)
ifeq ($(NV_RS_KERNEL_CALL_PADDING),1)
RUST_KERNEL_FLAGS += -Z patchable-function-entry=$(NV_RS_KERNEL_CALL_PADDING_BYTES),$(NV_RS_KERNEL_CALL_PADDING_BYTES)
export RUSTC_BOOTSTRAP := 1
endif
NV_RS_KERNEL_FN_ALIGN16 ?= $(if $(shell grep -q '^CONFIG_FUNCTION_ALIGNMENT_16B=y$$' $(call nv_rs_shell_quote,$(KERNEL_OUTPUT)/.config) 2>/dev/null && echo y),1,0)
ifeq ($(NV_RS_KERNEL_FN_ALIGN16),1)
RUST_KERNEL_FLAGS += -C llvm-args=-align-all-functions=4
endif
endif

# Matching580 conftest product selectors: ANY nonempty value enables a role.
# Export passes both inherited environment and explicit `make NAME=value` as data. No CPUID/Xen detection.
export VGX_BUILD VGX_KVM_BUILD VGX_DEVICE_VM_BUILD
RUST_RECEIPT_DIR ?= $(ROOT)/target/build-product
RUST_BUILD_PRODUCT_RECEIPT ?= $(RUST_RECEIPT_DIR)/config.json
RUST_BUILD_PRODUCT_FLAGS := $(shell VGX_BUILD=$(call nv_rs_shell_quote,$(VGX_BUILD)) VGX_KVM_BUILD=$(call nv_rs_shell_quote,$(VGX_KVM_BUILD)) VGX_DEVICE_VM_BUILD=$(call nv_rs_shell_quote,$(VGX_DEVICE_VM_BUILD)) python3 $(ROOT)/tools/timer-timeout-build-product.py --receipt $(RUST_BUILD_PRODUCT_RECEIPT))
ifeq ($(strip $(RUST_BUILD_PRODUCT_FLAGS)),)
$(error Cannot resolve Rust build-product configuration)
endif
RUST_KERNEL_FLAGS += $(RUST_BUILD_PRODUCT_FLAGS)
# Single 620 derivation for every consumer (bridge C define, kernel Rust cfg,
# cargo env), validated by the same parser the conformance checks use. A release
# only the modeset bridge supports (a driver profile's, e.g. 615.71.09) has no UVM
# layouts: the word is then `none`, which kernel-open/uvm_bridge/Kbuild refuses.
NV_RS_ABI_WORD := $(or $(TARGET_STOCK_ABI),$(NV_RS_TARGET_STOCK_ABI))
NV_RS_UVM_ABI_620 := $(shell python3 -c 'import sys; sys.path.insert(0, "$(ROOT)/tools"); import pathlib, stock_abi; t = stock_abi.target_abi(sys.argv[1], stock_abi.modeset_majors(pathlib.Path("$(ROOT)/src/nvidia/src/profile"))); m = (t or "580").split(".")[0]; print("none" if m not in stock_abi.UVM_SYMBOL_COUNT else int(m == "620"))' '$(NV_RS_ABI_WORD)' 2>/dev/null)
ifneq ($(NV_RS_ABI_WORD),)
ifeq ($(NV_RS_UVM_ABI_620),)
$(error unsupported target stock ABI '$(NV_RS_ABI_WORD)' (see tools/stock_abi.py))
endif
endif
export NV_RS_UVM_ABI_620
ifeq ($(NV_RS_UVM_ABI_620),1)
RUST_KERNEL_FLAGS += --cfg nv_rs_uvm_abi_620
endif
RUST_CALL_PADDING_RECEIPT ?= $(RUST_RECEIPT_DIR)/call-padding.txt
RUST_CALL_PADDING_STATE := $(if $(filter 1,$(NV_RS_KERNEL_CALL_PADDING)),1:$(NV_RS_KERNEL_CALL_PADDING_BYTES),0)
ifneq ($(strip $(shell cat $(call nv_rs_shell_quote,$(RUST_CALL_PADDING_RECEIPT)) 2>/dev/null)),$(strip $(RUST_CALL_PADDING_STATE)))
ifneq ($(shell mkdir -p $(call nv_rs_shell_quote,$(dir $(RUST_CALL_PADDING_RECEIPT))) && printf '%s\n' $(call nv_rs_shell_quote,$(RUST_CALL_PADDING_STATE)) > $(call nv_rs_shell_quote,$(RUST_CALL_PADDING_RECEIPT).tmp).$$$$ && mv -f $(call nv_rs_shell_quote,$(RUST_CALL_PADDING_RECEIPT).tmp).$$$$ $(call nv_rs_shell_quote,$(RUST_CALL_PADDING_RECEIPT)) && echo ok),ok)
$(error Cannot write Rust call-padding receipt $(RUST_CALL_PADDING_RECEIPT))
endif
endif
RUST_FLAGS_RECEIPT ?= $(RUST_RECEIPT_DIR)/rust-flags.txt
RUSTC_VERSION_STATE := $(shell cd $(call nv_rs_shell_quote,$(ROOT)) && $(call nv_rs_shell_quote,$(RUSTC)) -vV 2>/dev/null | tr '\n' ' ')
RUST_FLAGS_STATE := $(RUSTC_VERSION_STATE) $(RUST_KERNEL_FLAGS) $(RUST_KERNEL_EXTRA_FLAGS)
ifneq ($(shell printf '%s\n' $(call nv_rs_shell_quote,$(RUST_FLAGS_STATE)) | cmp -s - $(call nv_rs_shell_quote,$(RUST_FLAGS_RECEIPT)) 2>/dev/null && echo ok || (mkdir -p $(call nv_rs_shell_quote,$(dir $(RUST_FLAGS_RECEIPT))) && printf '%s\n' $(call nv_rs_shell_quote,$(RUST_FLAGS_STATE)) > $(call nv_rs_shell_quote,$(RUST_FLAGS_RECEIPT).tmp).$$$$ && mv -f $(call nv_rs_shell_quote,$(RUST_FLAGS_RECEIPT).tmp).$$$$ $(call nv_rs_shell_quote,$(RUST_FLAGS_RECEIPT)) && echo ok)),ok)
$(error Cannot write Rust flags receipt $(RUST_FLAGS_RECEIPT))
endif
RUST_BINUTILS_RECEIPT ?= $(RUST_RECEIPT_DIR)/binutils.txt
RUST_BINUTILS_STATE := $(shell for tool in $(call nv_rs_shell_quote,$(AR)) $(call nv_rs_shell_quote,$(NM)) $(call nv_rs_shell_quote,$(LD)) $(call nv_rs_shell_quote,$(OBJCOPY)); do p=$$(command -v "$$tool" 2>/dev/null || printf '%s' "$$tool"); v=$$("$$tool" --version 2>&1 | head -n 1); printf '%s=%s|%s;' "$$tool" "$$p" "$$v"; done)
ifneq ($(shell printf '%s\n' $(call nv_rs_shell_quote,$(RUST_BINUTILS_STATE)) | cmp -s - $(call nv_rs_shell_quote,$(RUST_BINUTILS_RECEIPT)) 2>/dev/null && echo ok || (mkdir -p $(call nv_rs_shell_quote,$(dir $(RUST_BINUTILS_RECEIPT))) && printf '%s\n' $(call nv_rs_shell_quote,$(RUST_BINUTILS_STATE)) > $(call nv_rs_shell_quote,$(RUST_BINUTILS_RECEIPT).tmp).$$$$ && mv -f $(call nv_rs_shell_quote,$(RUST_BINUTILS_RECEIPT).tmp).$$$$ $(call nv_rs_shell_quote,$(RUST_BINUTILS_RECEIPT)) && echo ok)),ok)
$(error Cannot write Rust binutils receipt $(RUST_BINUTILS_RECEIPT))
endif
# Per-configuration content keys isolate shared rlibs and audit intermediates
# so overlapping builds with different flags or binutils cannot overwrite or
# reuse each other's outputs.
# Minimal guest build hosts may lack coreutils sha256sum. Keep the same key bytes.
nv_rs_digest_stdin := sha256sum
ifeq ($(shell command -v sha256sum 2>/dev/null),)
nv_rs_digest_stdin := python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
endif
RUST_CONFIG_KEY := $(shell printf '%s\n%s\n%s\n' $(call nv_rs_shell_quote,$(RUST_BUILD_PRODUCT_FLAGS)) $(call nv_rs_shell_quote,$(RUST_CALL_PADDING_STATE)) $(call nv_rs_shell_quote,$(RUST_FLAGS_STATE)) | $(nv_rs_digest_stdin) | cut -c1-16)
RUST_BINUTILS_KEY := $(shell printf '%s\n' $(call nv_rs_shell_quote,$(RUST_BINUTILS_STATE)) | $(nv_rs_digest_stdin) | cut -c1-16)
ifeq ($(strip $(RUST_CONFIG_KEY)),)
$(error Cannot compute RUST_CONFIG_KEY)
endif
ifeq ($(strip $(RUST_BINUTILS_KEY)),)
$(error Cannot compute RUST_BINUTILS_KEY)
endif
RUST_KERNEL_RLIB_DIR := $(ROOT)/target/kernel-rlib/$(RUST_CONFIG_KEY)
NV_RS_PRIOR_DEFAULT_GOAL := $(.DEFAULT_GOAL)
NV_RS_ARM_SYSROOT_READY :=
ifeq ($(RUST_KERNEL_TARGET)-$(NV_RS_KERNEL_SCS),aarch64-unknown-none-1)
# The distributed core may use x18 even if every local crate reserves it.
# The configuration key above already includes the compiler and target flags.
NV_RS_ARM_SYSROOT := $(RUST_KERNEL_RLIB_DIR)/sysroot
NV_RS_ARM_STD_FLAGS := $(filter-out --edition=% --crate-type=% --target=% --emit=%,$(RUST_KERNEL_FLAGS)) -Cembed-bitcode=yes
RUST_KERNEL_FLAGS += --sysroot=$(NV_RS_ARM_SYSROOT)
# Build in a private directory so stale archives cannot enter this sysroot.
# Enough codegen units keep the weak C builtins in separable archive members
# for prepare_kernel_archive.py. Never change rustup's installed libraries.
NV_RS_ARM_SYSROOT_READY := $(NV_RS_ARM_SYSROOT)/.ready
$(NV_RS_ARM_SYSROOT_READY): $(ROOT)/utils.mk $(ROOT)/rust-toolchain.toml $(ROOT)/Cargo.lock
	@set -eu; cd "$(ROOT)"; mkdir -p "$(RUST_KERNEL_RLIB_DIR)"; \
	tmp=$$(mktemp -d "$(RUST_KERNEL_RLIB_DIR)/std.XXXXXXXX"); \
	trap 'rm -rf "$$tmp"' EXIT; \
	unset CARGO_ENCODED_RUSTFLAGS; \
	RUSTC_BOOTSTRAP=1 RUSTC="$(RUSTC)" CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1024 \
	RUSTFLAGS="$(NV_RS_ARM_STD_FLAGS)" \
	"$(CARGO)" -Zbuild-std=core build --locked --offline --release -p nv-rs-abi \
	    --target $(RUST_KERNEL_TARGET) --target-dir "$$tmp/build"; \
	lib="$(NV_RS_ARM_SYSROOT)/lib/rustlib/$(RUST_KERNEL_TARGET)/lib"; \
	mkdir -p "$$lib"; \
	for name in core compiler_builtins; do \
	    find "$$tmp/build" -name "lib$$name-*.rlib" -type f -exec cp {} "$$tmp/" \;; \
	    set -- "$$tmp"/lib$$name-*.rlib; test "$$#" = 1; \
	    mv -f "$$1" "$$lib/lib$$name.rlib"; \
	done; touch "$@"
endif
# Explicit absolute targets work before OUT is assigned by src/nvidia/Makefile.
# EXTRA_PREREQS preserves the original first prerequisite used by rustc $<.
# Changed receipts invalidate every Rust artifact using the selected configuration and compiler flags.
ifeq ($(RUST_RECEIPT_DIR),$(ROOT)/target/build-product)
$(ROOT)/kernel-open/nvidia/libnv_rs_abi.rlib \
$(ROOT)/kernel-open/nvidia/libnv_rs_core.rlib \
$(ROOT)/kernel-open/nvidia/libnv_rs_kernel.a: .EXTRA_PREREQS := $(RUST_BUILD_PRODUCT_RECEIPT) $(RUST_CALL_PADDING_RECEIPT) $(RUST_FLAGS_RECEIPT)
$(ROOT)/kernel-open/nvidia/libnv_rs_kernel.kernel.a \
$(ROOT)/kernel-open/nvidia/nv-rust.o_binary: .EXTRA_PREREQS := $(RUST_BINUTILS_RECEIPT)
endif
.DEFAULT_GOAL := $(NV_RS_PRIOR_DEFAULT_GOAL)
