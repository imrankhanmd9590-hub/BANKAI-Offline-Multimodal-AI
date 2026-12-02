package com.example.executorchllamademo

object NhsDirectoryFormatter {

    fun format(
        request: FacilitySearchRequest,
        sites: List<NhsSite>,
        language: String
    ): String {

        val area = request.area.orEmpty()
        val hindi = language == "hi"

        if (sites.isEmpty()) {
            return if (hindi) {
                "NHS की ऑफ़लाइन सूची में ${area} के लिए " +
                    "${request.serviceName} का मिलान नहीं मिला। " +
                    "इसका मतलब यह नहीं कि वहाँ सेवा उपलब्ध नहीं है। " +
                    "यह सूची केवल NHS ट्रस्ट-साइट रिकॉर्ड दिखाती है। " +
                    "जानकारी की पुष्टि आधिकारिक NHS सेवा खोज से करें।"
            } else {
                "No matching ${request.serviceName} records were found " +
                    "for $area in this offline NHS trust-site subset. " +
                    "This does not mean no such facility exists. " +
                    "Check an official NHS service finder for current options."
            }
        }

        return buildString {
            if (hindi) {
                appendLine(
                    "NHS ऑफ़लाइन साइट सूची — $area"
                )
            } else {
                appendLine(
                    "Offline NHS site records — $area"
                )
            }

            appendLine()

            sites.forEachIndexed { index, site ->
                appendLine("${index + 1}. ${site.name}")

                val location = listOf(
                    site.address,
                    site.town,
                    site.postcode
                ).filter {
                    it.isNotBlank()
                }.joinToString(", ")

                appendLine(location)

                if (!site.telephone.isNullOrBlank()) {
                    appendLine(
                        "Listed telephone: ${site.telephone}"
                    )
                }

                appendLine("ODS code: ${site.odsCode}")

                if (site.otherOdsCodes.isNotEmpty()) {
                    appendLine(
                        "Additional grouped ODS codes: " +
                            site.otherOdsCodes.joinToString(", ")
                    )
                }

                if (site.cdcCoded) {
                    appendLine(
                        "ODS role: Community Diagnostic Centre"
                    )
                }

                appendLine()
            }

            if (hindi) {
                appendLine(
                    "ध्यान दें: ये NHS के संगठन-साइट रिकॉर्ड हैं। " +
                        "इनसे अस्पताल की सेवाओं, टेस्ट, समय, " +
                        "रेफरल या वर्तमान उपलब्धता की पुष्टि नहीं होती।"
                )
                appendLine(
                    "परिणाम दूरी या चिकित्सकीय उपयुक्तता " +
                        "के अनुसार क्रमित नहीं हैं।"
                )
            } else {
                appendLine(
                    "Important: These are NHS organisation-site records, " +
                        "not a verified list of distinct hospitals or " +
                        "available clinical services."
                )
                appendLine(
                    "Confirm diagnostic tests, referral requirements, " +
                        "contact details and opening hours with the provider."
                )
                appendLine(
                    "Results are alphabetical matches, not ranked " +
                        "by distance or clinical suitability. " +
                        "This selection may not show every site."
                )
            }

            appendLine()
            append(OfflineNhsDirectory.ATTRIBUTION)
        }
    }
}
