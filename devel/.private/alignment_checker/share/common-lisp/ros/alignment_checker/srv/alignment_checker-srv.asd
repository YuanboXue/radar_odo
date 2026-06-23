
(cl:in-package :asdf)

(defsystem "alignment_checker-srv"
  :depends-on (:roslisp-msg-protocol :roslisp-utils )
  :components ((:file "_package")
    (:file "AlignmentData" :depends-on ("_package_AlignmentData"))
    (:file "_package_AlignmentData" :depends-on ("_package"))
  ))