# WholeChip Licensing — Open-Source (AGPL-3.0) & Commercial License

Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI). All rights reserved.

**WholeChip** (`https://github.com/RavenscarAI/WholeChip`) is dual-licensed by **Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI)** under:

1. **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE), or
2. **Ravenscar AI Commercial License** — available directly from Ravenscar AI for organizations that want to use or distribute WholeChip without AGPL-3.0 copyleft obligations.

---

## 1. GNU AGPL-3.0 (Open Source)

You may use, study, modify, and redistribute WholeChip — including for commercial, academic, or personal purposes — under the full terms of the **GNU Affero General Public License v3.0** ([LICENSE](LICENSE)).

In plain summary *(the verbatim text in [LICENSE](LICENSE) governs in all cases)*:
- If you distribute WholeChip or modified versions of it, you must license the combined work under AGPL-3.0 and provide the corresponding source code.
- If you modify WholeChip and make it available to users over a network (Section 13 of AGPL-3.0), you must offer those users an opportunity to receive the corresponding source code of your modified version under AGPL-3.0.

---

## 2. Ravenscar AI Commercial License

A commercial license grants a separate, non-AGPL right from **Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI)** to integrate WholeChip's Swift, Metal 4.1 FP8 NAX, and Apple Neural Engine components into proprietary closed-source software, native macOS applications, or private hosted services without AGPL-3.0 source-disclosure obligations.

Available commercial engagements:
- **Commercial Software License:** Closed-source embedding rights for the WholeChip training, distillation, and hardware probe libraries in this repository.
- **Custom Apple Silicon Engineering:** Contract kernel engineering, FP8 training integration, and private on-premise Apple Silicon optimization engagements.

### Third-Party Components Not Covered by a WholeChip Commercial License
A commercial license from Ravenscar AI covers **only** original WholeChip source code owned by Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI). It does **not** grant rights to:
- Apple private frameworks (`AppleNeuralEngine.framework`, `Espresso.framework`) or macOS system software (WholeChip resolves these dynamically at runtime; Apple Inc. may modify or remove private interfaces in any macOS release, and App Store distribution is not supported for private-framework targets).
- Third-party open-source dependencies or model weights referenced by optional scripts (`MLX`, `mlx-lm`, Meta's Muse Glimmer 1.5, NetProjects' LayerFit™ TCQ builds, or Sushi), which remain governed by their respective licenses (see [CREDITS.md](CREDITS.md)).

---

## Licensing & Engineering Inquiries

- **Email:** hello@ravenscar.ai
- **Project Page:** https://ravenscar.ai/wholechip
- **GitHub:** https://github.com/RavenscarAI/WholeChip
- **X:** https://x.com/RavenscarAI (`@RavenscarAI`)
