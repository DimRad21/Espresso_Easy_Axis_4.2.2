
#ifndef SCRIPT_INTERFACE_CONSTRAINTS_ACHOMOGENEOUSMAGNETICFIELD_HPP
#define SCRIPT_INTERFACE_CONSTRAINTS_ACHOMOGENEOUSMAGNETICFIELD_HPP

#include "core/constraints/Constraint.hpp"
#include "core/constraints/ACMagneticField.hpp"

#include "script_interface/ScriptInterface.hpp"
#include "script_interface/constraints/Constraint.hpp"

#include <utils/Vector.hpp>
#include <memory>

namespace ScriptInterface {
namespace Constraints {

class ACMagneticField : public Constraint {
public:
  ACMagneticField()
      : m_constraint(new ::Constraints::ACMagneticField()) {
    add_parameters({{"direction",
                     [this](Variant const &v) {
                       m_constraint->set_direction(get_value<Utils::Vector3d>(v));
                     },
                     [this]() { return m_constraint->direction();}
                      },
                    {"magnitude",
                     [this](Variant const &v) {
                       m_constraint->set_magnitude(get_value<double>(v));
                     },
                     [this]() { return m_constraint->magnitude();}
                    },
                    {"frequency",
                     [this](Variant const &v) {
                       m_constraint->set_frequency(get_value<double>(v));
                     },
                     [this]() { return m_constraint->frequency();}
                    },
                     {"phase_shift",
                     [this](Variant const &v) {
                       m_constraint->set_phase_shift(get_value<double>(v));
                     },
                     [this]() { return m_constraint->phase_shift();}
                     }});
  }

  std::shared_ptr<::Constraints::Constraint> constraint() override {
    return std::static_pointer_cast<::Constraints::Constraint>(m_constraint);
  }
  std::shared_ptr<const ::Constraints::Constraint> constraint() const override {
    return std::static_pointer_cast<::Constraints::Constraint>(m_constraint);
  }
  std::shared_ptr<::Constraints::ACMagneticField>
  ac_magnetic_field() const {
    return m_constraint;
  }

private:
  /* The actual constraint */
  std::shared_ptr<::Constraints::ACMagneticField> m_constraint;
};

} /* namespace Constraints */
} /* namespace ScriptInterface */

#endif
