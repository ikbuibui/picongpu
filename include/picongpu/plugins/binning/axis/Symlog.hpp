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

#include <array>
#include <cmath>
#include <cstdint>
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
            if(std::abs(val) <= threshold)
            {
                return val / threshold;
            }
            else
            {
                return std::copysign(1.0 + std::log(std::abs(val) / threshold), val);
            }
        }

        /**
         * Inverse transform from symlog space to real space
         */
        static double symlogInverseTransform(double y, double threshold)
        {
            if(std::abs(y) <= 1.0)
            {
                return y * threshold;
            }
            else
            {
                return std::copysign(threshold * std::exp(std::abs(y) - 1.0), y);
            }
        }

        void initBinEdges()
        {
            binEdges.reserve(axisSplit.nBins + 1);

            // Transform min and max to symlog space
            double yMin = symlogTransform(axisSplit.m_range.min, linearThresholdSI);
            double yMax = symlogTransform(axisSplit.m_range.max, linearThresholdSI);
            double yRange = yMax - yMin;

            // Create evenly spaced bins in transformed space
            for(size_t i = 0; i <= axisSplit.nBins; i++)
            {
                double y = yMin + (i * yRange) / axisSplit.nBins;
                double edge = symlogInverseTransform(y, linearThresholdSI);
                binEdges.emplace_back(edge);
            }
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
            /** Dimensionless transformed range */
            Range<ScalingType> symlogPicRange;
            // 1/yRange
            ScalingType invYRange;
            /** Enable or disable allocation of extra bins for out of range particles */
            bool overflowEnabled;
            /** Number of bins excluding overflow */
            uint32_t nBins;

            static ScalingType checkedThresholdPIC(double thresholdSI, std::array<double, numUnits> const& units)
            {
                auto const thresholdPIC = static_cast<ScalingType>(toPICUnits(thresholdSI, units));
                if(!std::isfinite(thresholdPIC) || thresholdPIC <= ScalingType(0))
                    throw std::domain_error("Linear threshold must be finite and positive in PIC units");
                return thresholdPIC;
            }

            constexpr SymlogAxisKernel(
                T_AttrFunctor const& attrFunc,
                AxisSplitting<T_Attribute> const& axisSplit,
                double linearThreshold,
                std::array<double, numUnits> const& unitsArr)
                : getAttributeValue{attrFunc}
                , picRange{toPICUnits(axisSplit.m_range.min, unitsArr), toPICUnits(axisSplit.m_range.max, unitsArr)}
                , linearThresholdPIC{checkedThresholdPIC(linearThreshold, unitsArr)}
                , symlogPicRange{
                      symlogTransformKernel(static_cast<ScalingType>(picRange.min)),
                      symlogTransformKernel(static_cast<ScalingType>(picRange.max))}
                , invYRange{ScalingType(1) / (symlogPicRange.max - symlogPicRange.min)}
                , overflowEnabled{axisSplit.enableOverflowBins}
                , nBins{axisSplit.nBins}
            {
            }

            /**
             * Kernel-side symlog transform
             */
            ALPAKA_FN_HOST_ACC ScalingType symlogTransformKernel(ScalingType val) const
            {
                auto const absVal = math::abs(val);
                if(absVal <= linearThresholdPIC)
                    return val / linearThresholdPIC;
                return math::copysign(ScalingType(1) + math::log(absVal / linearThresholdPIC), val);
            }

            template<typename... Args>
            ALPAKA_FN_HOST_ACC std::pair<bool, uint32_t> getBinIdx(Args const&... args) const
            {
                auto const val = getAttributeValue(args...);
                if(val < picRange.min)
                    return {overflowEnabled, 0u};
                if(val >= picRange.max)
                    return {overflowEnabled, overflowEnabled ? nBins + 1u : 0u};
                if(!(val >= picRange.min)) // NaN
                    return {false, 0u};

                auto const y = symlogTransformKernel(static_cast<ScalingType>(val));
                auto const coordinate = static_cast<double>((y - symlogPicRange.min) * invYRange * nBins);
                // Clamp before converting so rounding cannot produce an overflow-bin index.
                auto const lastBin = static_cast<double>(nBins - 1u);
                auto const rangeIdx = coordinate > 0.0 ? static_cast<uint32_t>(math::min(coordinate, lastBin)) : 0u;
                return {true, rangeIdx + (overflowEnabled ? 1u : 0u)};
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
            return sAK.nBins + (sAK.overflowEnabled ? 2u : 0u);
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
