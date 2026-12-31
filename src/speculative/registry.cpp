#include "speculative/drafter.h"

#include "speculative/dflash2_drafter.h"
#include "speculative/dflash_drafter.h"
#include "speculative/mtp_drafter.h"
#include "speculative/ngram_drafter.h"

namespace lhm::spec {

std::unique_ptr<Drafter> create_drafter(Method method) {
    switch (method) {
    case Method::Ngram:   return std::make_unique<NgramDrafter>();
    case Method::Mtp:     return std::make_unique<MtpDrafter>();
    case Method::DFlash:  return std::make_unique<DFlashDrafter>();
    case Method::DFlash2: return std::make_unique<DFlash2Drafter>();
    }
    return nullptr;
}

} // namespace lhm::spec
