/* Copyright 2025-2025 Tapish Narwal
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace picongpu::plugins::binning::axis
{
    /**
     * Symlog (symmetric log) axis with linear behavior near zero and logarithmic behavior for large values.
     * Similar to matplotlib's symlog scale.
     * The axis has a linear region within [-linearThreshold, linearThreshold] and logarithmic regions outside.
     * Bins are distributed to maintain smooth transitions at the threshold boundaries.
     * If overflow bins are enabled, allocates 2 extra bins for under and overflow.
     */
    template<typename T_Attribute, typename T_AttrFunctor>
    class SymlogAxis
    {
    private:
        /**
         * Transform value to symlog space
         * For |val| <= threshold: returns val/threshold (normalized linear)
         * For |val| > threshold: returns sign(val) * (1 + log(|val|/threshold))
         */
        static double symlogTransform(double val, double threshold)
        {
            auto const magnitude = std::abs(val);
            if(magnitude <= threshold)
                return val / threshold;
            auto const ratio = magnitude / threshold;
            auto const logRatio = std::isfinite(ratio) ? std::log(ratio) : std::log(magnitude) - std::log(threshold);
            return std::copysign(1.0 + logRatio, val);
        }

        /**
         * Inverse transform from symlog space to real space
         */
        static double symlogInverseTransform(double y, double threshold)
        {
            if(std::abs(y) <= 1.0)
                return y * threshold;
            auto const exponent = std::abs(y) - 1.0;
            auto const factor = std::exp(exponent);
            // exp(exponent) can overflow even though the corresponding edge is finite.
            auto const magnitude
                = std::isfinite(factor) ? threshold * factor : std::exp(std::log(threshold) + exponent);
            return std::copysign(magnitude, y);
        }

        void initBinEdges()
        {
            binEdges.reserve(axisSplit.nBins + 1);

            auto const min = static_cast<double>(axisSplit.m_range.min);
            auto const max = static_cast<double>(axisSplit.m_range.max);
            auto const yMin = symlogTransform(min, linearThresholdSI);
            auto const yMax = symlogTransform(max, linearThresholdSI);

            binEdges.emplace_back(min);
            for(size_t i = 1; i < axisSplit.nBins; ++i)
            {
                auto const y = yMin + (i * (yMax - yMin)) / axisSplit.nBins;
                binEdges.emplace_back(symlogInverseTransform(y, linearThresholdSI));
            }
            binEdges.emplace_back(max);
        }

    public:
        using Type = T_Attribute;
        using ScalingType = std::conditional_t<
            std::is_integral_v<T_Attribute>,
            std::conditional_t<sizeof(T_Attribute) <= 4, float_X, double>,
            T_Attribute>;

        AxisSplitting<T_Attribute> axisSplit;
        /** Axis name, written out to OpenPMD */
        std::string label;
        /** Units(Dimensionality) of the axis */
        std::array<double, numUnits> units;
        /** Linear threshold in SI units */
        double linearThresholdSI;
        /** axisSplit.nBins + 1 bin edges in SI units */
        std::vector<double> binEdges;

        struct SymlogAxisKernel
        {
            /** Function to place particle on axis */
            T_AttrFunctor getAttributeValue;
            /** Range and linear threshold in PIC units */
            Range<T_Attribute> picRange;
            ScalingType linearThresholdPIC;
            bool overflowEnabled;
            uint32_t regularBins;
            ScalingType cutoff;

            struct Binning
            {
                ScalingType yMin;
                ScalingType scale;
                ScalingType inverseThreshold;
                ScalingType logThreshold;
                bool useLogDifference;
            };

            Binning binning;

            static ScalingType checkedThresholdPIC(double thresholdSI, std::array<double, numUnits> const& units)
            {
                auto const thresholdPIC = toPICUnits(thresholdSI, units);
                if(!std::isfinite(thresholdSI) || thresholdSI <= 0.0 || !std::isfinite(thresholdPIC)
                   || thresholdPIC <= 0.0 || thresholdPIC > std::numeric_limits<ScalingType>::max()
                   || static_cast<ScalingType>(thresholdPIC) == ScalingType{0})
                    throw std::domain_error("Linear threshold must be finite and positive in SI and PIC units");
                return static_cast<ScalingType>(thresholdPIC);
            }

            static Binning makeBinning(Range<T_Attribute> const& range, ScalingType threshold, uint32_t bins)
            {
                auto const min = static_cast<double>(range.min);
                auto const max = static_cast<double>(range.max);
                if(!std::isfinite(min) || !std::isfinite(max))
                    throw std::domain_error("Symlog axis range must be finite");
                auto const yMin = symlogTransform(min, threshold);
                auto const yMax = symlogTransform(max, threshold);
                auto const scale = static_cast<double>(bins) / (yMax - yMin);
                if(!std::isfinite(scale) || scale > std::numeric_limits<ScalingType>::max()
                   || !(static_cast<ScalingType>(yMin) < static_cast<ScalingType>(yMax)))
                    throw std::domain_error("Symlog axis range or scale is not representable in PIC units");
                auto const maxMagnitude = static_cast<ScalingType>(std::max(std::abs(min), std::abs(max)));
                auto const useLogDifference
                    = static_cast<double>(maxMagnitude) / threshold > std::numeric_limits<ScalingType>::max();
                auto inverseThreshold = detail::normalReciprocalOrZero(threshold);
                // The linear core can still use the reciprocal when the tails use a log difference.
                if(!useLogDifference && !std::isfinite(maxMagnitude * inverseThreshold))
                    inverseThreshold = ScalingType{0};
                return {
                    static_cast<ScalingType>(yMin),
                    static_cast<ScalingType>(scale),
                    inverseThreshold,
                    useLogDifference ? static_cast<ScalingType>(std::log(static_cast<double>(threshold)))
                                     : ScalingType{0},
                    useLogDifference};
            }

            SymlogAxisKernel(
                T_AttrFunctor const& attrFunc,
                AxisSplitting<T_Attribute> const& axisSplit,
                double linearThreshold,
                std::array<double, numUnits> const& unitsArr)
                : getAttributeValue{attrFunc}
                , picRange{toPICUnits(axisSplit.m_range.min, unitsArr), toPICUnits(axisSplit.m_range.max, unitsArr)}
                , linearThresholdPIC{checkedThresholdPIC(linearThreshold, unitsArr)}
                , overflowEnabled{axisSplit.enableOverflowBins}
                , regularBins{axisSplit.nBins}
                , cutoff{detail::regularBinCutoff<ScalingType>(regularBins)}
                , binning{makeBinning(picRange, linearThresholdPIC, regularBins)}
            {
            }

            ALPAKA_FN_HOST_ACC ScalingType symlogTransformKernel(ScalingType val) const
            {
                auto const inCore = math::abs(val) <= linearThresholdPIC;
                if(!inCore && binning.useLogDifference)
                    return math::copysign(ScalingType{1} + (math::log(math::abs(val)) - binning.logThreshold), val);

                auto const normalized = binning.inverseThreshold != ScalingType{0} ? val * binning.inverseThreshold
                                                                                   : val / linearThresholdPIC;
                if(inCore)
                    return normalized;
                return math::copysign(ScalingType{1} + math::log(math::abs(normalized)), val);
            }

            template<typename... Args>
            ALPAKA_FN_HOST_ACC std::pair<bool, uint32_t> getBinIdx(Args const&... args) const
            {
                auto const val = getAttributeValue(args...);
                if(!(val >= picRange.min && val < picRange.max))
                    return detail::outOfRangeBin(val, picRange, regularBins, overflowEnabled);

                auto const y = symlogTransformKernel(static_cast<ScalingType>(val));
                auto const coordinate = (y - binning.yMin) * binning.scale;
                return {
                    true,
                    detail::regularBin(coordinate, cutoff, regularBins) + static_cast<uint32_t>(overflowEnabled)};
            }
        };

        SymlogAxisKernel sAK;

        SymlogAxis(
            AxisSplitting<T_Attribute> const& axSplit,
            T_AttrFunctor const& attrFunctor,
            double linearThreshold,
            std::string const& label,
            std::array<double, numUnits> const& units)
            : axisSplit{axSplit}
            , label{label}
            , units{units}
            , linearThresholdSI{linearThreshold}
            , sAK{attrFunctor, axisSplit, linearThreshold, units}
        {
            initBinEdges();
        }

        constexpr uint32_t getNBins() const
        {
            return sAK.regularBins + (sAK.overflowEnabled ? 2u : 0u);
        }

        double getUnitConversion() const
        {
            return getConversionFactor(units);
        }

        SymlogAxisKernel getAxisKernel() const
        {
            return sAK;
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
     * @details Creates a symlog (symmetric log) axis
     * @tparam T_Attribute Type of the attribute
     * @param axisSplitting Range and number of bins
     * @param linearThreshold Threshold for linear region (in SI units)
     * @param functorDescription Functor and metadata
     */
    template<typename T_Attribute, typename T_FunctorDescription>
    HINLINE auto createSymlog(
        AxisSplitting<T_Attribute> const& axSplit,
        double linearThreshold,
        T_FunctorDescription const& functorDesc)
    {
        static_assert(
            std::is_same_v<typename T_FunctorDescription::QuantityType, T_Attribute>,
            "Access functor return type and range type should be the same");

        return SymlogAxis<T_Attribute, typename T_FunctorDescription::FunctorType>(
            axSplit,
            functorDesc.functor,
            linearThreshold,
            functorDesc.name,
            functorDesc.units);
    }

} // namespace picongpu::plugins::binning::axis
