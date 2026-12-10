/* Copyright 2024-2024 Tapish Narwal
 *
 * This file is part of PIConGPU.
 *
 * PIConGPU is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PIConGPU is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with PIConGPU.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "picongpu/plugins/binning/UnitConversion.hpp"
#include "picongpu/plugins/binning/axis/Axis.hpp"

#include <pmacc/math/math.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace picongpu
{
    namespace plugins::binning
    {
        namespace axis
        {
            /**
             * Log axis with logarithmically sized bins.
             * Similar to geompace from numpy
             * Axis splitting is defined with min, max and n_bins.
             * A bin with edges a and b is a closed-open interval [a,b)
             * If overflow bins are enabled, allocates 2 extra bins, for under and overflow. These are bin index 0 and
             * (n_bins+2)-1
             * WARNING: For integral valued axes, the LogAxis always suffers from floating point erros, and can for
             * certain axis splittings and value combinations under or over estimate the bin index
             */
            template<typename T_Attribute, typename T_AttrFunctor>
            class LogAxis
            {
                static constexpr double log2e = 1.4426950408889634074;

                static bool narrowRange(double ratio)
                {
                    return ratio >= 0.875 && ratio <= 1.125;
                }

                static double logSpan(double min, double max)
                {
                    auto const ratio = max / min;
                    if(narrowRange(ratio))
                        return std::log1p((max - min) / min) * log2e;
                    if(std::isnormal(ratio))
                        return std::log2(ratio);
                    return std::log2(std::abs(max)) - std::log2(std::abs(min));
                }

                void initBinEdges()
                {
                    binEdges.reserve(axisSplit.nBins + 1);
                    auto const min = static_cast<double>(axisSplit.m_range.min);
                    auto const max = static_cast<double>(axisSplit.m_range.max);
                    auto const span = logSpan(min, max);
                    auto const ratio = max / min;
                    auto const log2AbsMin = std::log2(std::abs(min));
                    binEdges.emplace_back(min);
                    for(size_t i = 1; i < axisSplit.nBins; ++i)
                    {
                        auto const x = (static_cast<double>(i) / axisSplit.nBins) * span;
                        double edge;
                        if(narrowRange(ratio))
                            edge = std::fma(min, std::expm1(x / log2e), min);
                        else if(std::isnormal(ratio))
                            edge = min * std::exp2(x);
                        else
                            edge = std::copysign(std::exp2(log2AbsMin + x), min);
                        binEdges.emplace_back(edge);
                    }
                    binEdges.emplace_back(max);
                }

            public:
                using Type = T_Attribute;
                /**
                 * This type is used for the scaling and to hold the log of the attribute values
                 * Scaling is the multiplication factor used to scale (val-min) to find the bin idx
                 * The type of the scaling depends on the Attribute type and is set to provide "reasonable" precision
                 * For integral types <= 4 bytes it is float, else it is double
                 * For floating point types it is the identity function
                 **/
                using ScalingType = std::conditional_t<
                    std::is_integral_v<T_Attribute>,
                    std::conditional_t<sizeof(T_Attribute) <= 4, float_X, double>,
                    T_Attribute>;

                AxisSplitting<T_Attribute> axisSplit;
                /** Axis name, written out to OpenPMD */
                std::string label;
                /** Units(Dimensionality) of the axis */
                std::array<double, numUnits> units;
                /** axisSplit.nBins + 1 bin edges in SI units */
                std::vector<double> binEdges;

                /**
                 * @TODO store edges? Copmute once at the beginning and store for later to print at every
                 * iteration, also to be used in search based binning
                 */
                struct LogAxisKernel
                {
                    /** Function to place particle on axis, returns same type as min and max */
                    T_AttrFunctor getAttributeValue;
                    /**
                     * Min and max values in the range of the binning. Values outside this range are
                     * placed in overflow bins
                     * Range in PIC units
                     * Usage in log axis assumes toPICUnits doesnt flip sign
                     */
                    Range<T_Attribute> picRange;
                    /** Enable or disable allocation of extra bins for out of range particles*/
                    bool overflowEnabled;
                    uint32_t regularBins;
                    ScalingType cutoff;

                    enum class LogMode : uint8_t
                    {
                        Multiply,
                        Difference,
                        Relative
                    };

                    struct Binning
                    {
                        ScalingType scale;
                        // Reciprocal in Multiply/Relative mode, or log2(abs(min)) in Difference mode.
                        ScalingType reference;
                        ScalingType prescale; // Used for the relative displacement only.
                        LogMode mode;
                    };

                    Binning binning;

                    static Binning makeBinning(Range<T_Attribute> const& range, uint32_t bins)
                    {
                        auto const min = static_cast<double>(range.min);
                        auto const max = static_cast<double>(range.max);
                        if(!(min > 0 || max < 0) || !std::isfinite(min) || !std::isfinite(max))
                            throw std::domain_error("Log axis range must be finite and must not include zero");
                        auto const ratio = max / min;
                        auto const useRelative = narrowRange(ratio);
                        // Match the base used by the kernel: natural for log1p, base two otherwise.
                        auto const span = useRelative ? std::log1p((max - min) / min) : logSpan(min, max);
                        auto const scale = static_cast<double>(bins) / span;
                        if(!std::isfinite(scale) || std::abs(scale) > std::numeric_limits<ScalingType>::max()
                           || !(static_cast<ScalingType>(min) < static_cast<ScalingType>(max)))
                            throw std::domain_error("Log axis range or scale is not representable in PIC units");

                        auto const workingScale = static_cast<ScalingType>(scale);
                        if(useRelative)
                        {
                            auto const [prescale, inverse] = detail::scaledReciprocal(static_cast<ScalingType>(min));
                            return {workingScale, inverse, prescale, LogMode::Relative};
                        }

                        auto const inverse = detail::normalReciprocalOrZero(static_cast<ScalingType>(min));
                        // The ratio at min is close to one. Check the other endpoint using the rounded
                        // reciprocal so the whole interval can use the same path.
                        if(ratio >= std::numeric_limits<ScalingType>::min()
                           && ratio <= std::numeric_limits<ScalingType>::max() && inverse != ScalingType{0}
                           && std::isnormal(static_cast<ScalingType>(max) * inverse))
                            return {workingScale, inverse, ScalingType{1}, LogMode::Multiply};
                        return {
                            workingScale,
                            static_cast<ScalingType>(std::log2(std::abs(min))),
                            ScalingType{1},
                            LogMode::Difference};
                    }

                    LogAxisKernel(
                        T_AttrFunctor const& attrFunc,
                        AxisSplitting<T_Attribute> const& axisSplit,
                        std::array<double, numUnits> const& unitsArr)
                        : getAttributeValue{attrFunc}
                        , picRange{toPICUnits(axisSplit.m_range.min, unitsArr), toPICUnits(axisSplit.m_range.max, unitsArr)}
                        , overflowEnabled{axisSplit.enableOverflowBins}
                        , regularBins{axisSplit.nBins}
                        , cutoff{detail::regularBinCutoff<ScalingType>(regularBins)}
                        , binning{makeBinning(picRange, regularBins)}
                    {
                    }

                    ALPAKA_FN_HOST_ACC ScalingType transformedDisplacement(ScalingType value) const
                    {
                        if(binning.mode == LogMode::Relative)
                        {
                            // Form the relative displacement directly for narrow axes: rounding
                            // value / min to 1 can otherwise swallow even several bins.
                            auto const min = static_cast<ScalingType>(picRange.min);
                            auto const relative = ((value - min) * binning.prescale) * binning.reference;
                            // Alpaka has no log1p wrapper. Use the typed device math entry points.
#if PMACC_DEVICE_COMPILE == 1
                            if constexpr(std::is_same_v<ScalingType, float>)
                                return ::log1pf(relative);
                            else
                                return ::log1p(relative);
#else
                            return std::log1p(relative);
#endif
                        }

                        auto const useDifference = binning.mode == LogMode::Difference;
                        auto const argument = useDifference ? math::abs(value) : value * binning.reference;
                        auto const logarithm = math::log2(argument);
                        return useDifference ? logarithm - binning.reference : logarithm;
                    }

                    template<typename... Args>
                    ALPAKA_FN_HOST_ACC std::pair<bool, uint32_t> getBinIdx(Args const&... args) const
                    {
                        auto val = getAttributeValue(args...);

                        static_assert(
                            std::is_same<decltype(val), T_Attribute>::value,
                            "The return type of the axisAttributeFunctor should be the same as the type of Axis "
                            "min/max ");

                        if(!(val >= picRange.min && val < picRange.max))
                            return detail::outOfRangeBin(val, picRange, regularBins, overflowEnabled);

                        auto const coordinate = transformedDisplacement(static_cast<ScalingType>(val)) * binning.scale;
                        return {
                            true,
                            detail::regularBin(coordinate, cutoff, regularBins)
                                + static_cast<uint32_t>(overflowEnabled)};
                    }
                };

                LogAxisKernel lAK;

                LogAxis(
                    AxisSplitting<T_Attribute> axSplit,
                    T_AttrFunctor attrFunctor,
                    std::string label,
                    std::array<double, numUnits> unit_arr) // add type T_Attribute to the default label string
                    : axisSplit{axSplit}
                    , label{label}
                    , units{unit_arr}
                    , lAK{attrFunctor, axisSplit, unit_arr}
                {
                    initBinEdges();
                }

                constexpr uint32_t getNBins() const
                {
                    return lAK.regularBins + (lAK.overflowEnabled ? 2u : 0u);
                }

                double getUnitConversion() const
                {
                    return getConversionFactor(units);
                }

                LogAxisKernel getAxisKernel() const
                {
                    return lAK;
                }

                /**
                 * @return bin edges in SI units
                 */
                std::vector<double> getBinEdgesSI() const
                {
                    return binEdges;
                }
            };

            /**
             * @details Creates a log Axis
             * @tparam T_Attribute Type of the deposition functor (This is also the type of min, max and return type of
             * the attrFunctor and if these types dont match this will throw an error)
             * @param axisSplitting
             * @param functorDescription
             */
            template<typename T_Attribute, typename T_FunctorDescription>
            HINLINE auto createLog(AxisSplitting<T_Attribute> const& axSplit, T_FunctorDescription const& functorDesc)
            {
                static_assert(
                    std::is_same_v<typename T_FunctorDescription::QuantityType, T_Attribute>,
                    "Access functor return type and range type should be the same");
                /** this is doing an implicit conversion to T_attribute for min, max and scaling */
                return LogAxis<T_Attribute, typename T_FunctorDescription::FunctorType>(
                    axSplit,
                    functorDesc.functor,
                    functorDesc.name,
                    functorDesc.units);
            }

        } // namespace axis
    } // namespace plugins::binning
} // namespace picongpu
